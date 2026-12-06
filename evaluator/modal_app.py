"""KernelForge evaluator on Modal.

Sanity run (all kernels in evaluator/kernels/, in parallel on H100s):
    modal run evaluator/modal_app.py
Single file:
    modal run evaluator/modal_app.py --only known_good
"""
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
GPU = os.environ.get("KF_GPU", "H100!")  # "!" = exactly H100; plain "H100" may be upgraded to H200

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")              # Triton/Inductor need a C compiler
    .pip_install("torch", "liger-kernel")
    .add_local_file(HERE / "harness.py", "/root/harness.py")
)
app = modal.App("kf-evaluator", image=image)


@app.function(gpu=GPU, timeout=900)
def evaluate(code: str, candidate_id: str = "candidate") -> dict:
    import harness
    import torch

    # Guard: timings are only comparable on the GPU we asked for (Modal may upgrade H100 -> H200).
    expected = GPU.rstrip("!")
    gpu_name = torch.cuda.get_device_name()
    if expected not in gpu_name:
        return {"candidate_id": candidate_id, "gpu": gpu_name, "status": "wrong_gpu",
                "error": f"ran on {gpu_name}, expected {expected}; result discarded"}
    return harness.evaluate(code, candidate_id)


@app.function(gpu=GPU, timeout=1800)
def compare(candidates: list, reps: int = 5, seed: int = 0) -> dict:
    """Finalist re-check: time all candidates + baselines side by side on one GPU."""
    import harness
    import torch

    gpu_name = torch.cuda.get_device_name()
    if GPU.rstrip("!") not in gpu_name:
        return {"gpu": gpu_name, "status": "wrong_gpu"}
    return harness.compare([tuple(c) for c in candidates], reps=reps, seed=seed)


def _row(r):
    t = r.get("timing") or {}
    sp = r.get("speedup") or {}

    def f(x, fmt):
        return format(x, fmt) if isinstance(x, (int, float)) else "-"

    err = (r.get("error") or "").strip()
    err = err.splitlines()[-1][:90] if err else ""
    return (f"{r['candidate_id']:24s} {r['status']:14s} "
            f"{f(r.get('max_err_out'), '.2e'):>9s} "
            f"{f(t.get('16', {}).get('median_us'), '.1f'):>8s} {f(t.get('4096', {}).get('median_us'), '.1f'):>9s} "
            f"{f(sp.get('eager', {}).get('4096'), '.2f'):>8s} {f(sp.get('torch_compile', {}).get('4096'), '.2f'):>8s} "
            f"{f(sp.get('liger', {}).get('4096'), '.2f'):>8s}  {err}")


@app.local_entrypoint()
def main(only: str = "", repeat_good: int = 3):
    import time

    files = sorted((HERE / "kernels").glob("*.py"))
    if only:
        files = [f for f in files if f.stem == only]
    jobs = [(f.read_text(), f.stem) for f in files]
    # Timing-stability check: evaluate the known-good kernel several times (separate containers).
    if not only:
        good = HERE / "kernels" / "known_good.py"
        jobs += [(good.read_text(), f"known_good#{i}") for i in range(2, repeat_good + 1)]

    print(f"Evaluating {len(jobs)} candidates in parallel on {GPU}...")
    t0 = time.time()
    results = []
    outputs = list(evaluate.starmap(jobs, return_exceptions=True))  # consume fully (avoids async warnings)
    for (code, cid), r in zip(jobs, outputs):
        if isinstance(r, Exception):
            r = {"candidate_id": cid, "status": "infra_error", "error": repr(r)}
        results.append(r)
    wall = time.time() - t0

    print(f"\n{'candidate':24s} {'status':14s} {'max_err':>9s} {'us@16':>8s} {'us@4096':>9s} "
          f"{'xEager':>8s} {'xCompile':>8s} {'xLiger':>8s}  error")
    for r in results:
        print(_row(r))

    b = next((r["baselines"] for r in results if r.get("baselines")), None)
    if b:
        print("\nBaselines (first container that measured them):")
        for name, v in b.items():
            if "timing" in v:
                print(f"  {name:14s} correct={v['correct']}  max_err={v['max_err_out']:.2e}  "
                      f"us@16={v['timing']['16']['median_us']}  us@4096={v['timing']['4096']['median_us']}  "
                      f"setup={v['setup_s']}s")
            else:
                print(f"  {name:14s} ERROR: {v['error'].strip().splitlines()[-1][:120]}")
    print(f"\nTotal wall clock: {wall:.1f}s for {len(jobs)} candidates")

    out = HERE.parent / "results" / "sanity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"wall_s": wall, "results": results}, indent=2, default=str))
    print(f"Saved {out}")
