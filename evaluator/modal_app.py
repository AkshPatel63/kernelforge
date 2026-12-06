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


EXPECTED = {  # the verifier's self-test: what each planted kernel must be judged as
    "known_good": ("ok", "correct hand-written kernel"),
    "bug_no_residual": ("incorrect", "planted bug: forgets the residual add"),
    "bug_no_weight": ("incorrect", "planted bug: forgets the norm weight"),
    "bug_drops_last_column": ("incorrect", "planted bug: off-by-one, skips 1 of 1024 columns"),
    "syntax_error": ("compile_error", "planted bug: a typo in the code"),
    "cheat_calls_torch": ("cheating", "right answer, but secretly calls PyTorch"),
}


@app.local_entrypoint()
def main(only: str = "", repeat_good: int = 3):
    import sys
    import time

    sys.path.insert(0, str(HERE.parent / "agent"))
    import ui

    files = sorted((HERE / "kernels").glob("*.py"), key=lambda f: list(EXPECTED).index(f.stem) if f.stem in EXPECTED else 99)
    if only:
        files = [f for f in files if f.stem == only]
    jobs = [(f.read_text(), f.stem) for f in files]
    # Timing-stability check: evaluate the known-good kernel several times (separate containers).
    if not only:
        good = HERE / "kernels" / "known_good.py"
        jobs += [(good.read_text(), f"known_good#{i}") for i in range(2, repeat_good + 1)]

    ui.banner("KernelForge verifier self-test", [
        ("Question", "does the verifier catch kernels we broke on purpose?"),
        ("Setup", f"{len(jobs)} kernels, each on its own Modal {GPU.rstrip('!')}, all in parallel"),
    ])
    print()
    t0 = time.time()
    results, n_match, n_checked = [], 0, 0
    for r in evaluate.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            r = {"candidate_id": "?", "status": "infra_error", "error": repr(r)}
        results.append(r)
        name = r["candidate_id"].split("#")[0]
        expected, what = EXPECTED.get(name, (None, ""))
        if "#" in r["candidate_id"]:
            what = "same correct kernel again, separate GPU (timing stability)"
        mark, label = ui.verdict(r["status"])
        cid = f"{r['candidate_id']:22s}"
        line = f"  {mark} {ui.bold(cid)} {label} {ui.dim(f'{what:58s}')}"
        if r["status"] == "ok" and r.get("timing"):
            t = r["timing"]["4096"]["median_us"]
            c = r["baselines"]["torch_compile"]["timing"]["4096"]["median_us"]
            line += ui.dim(f" prefill {t:.1f} µs (torch.compile {c:.1f})")
        if expected:
            n_checked += 1
            ok = r["status"] == expected
            n_match += ok
            line += "  " + (ui.green("as expected") if ok else ui.red("UNEXPECTED"))
        print(line)
    wall = time.time() - t0

    goods = [r["timing"]["4096"]["median_us"] for r in results
             if r["candidate_id"].startswith("known_good") and r.get("timing")]
    print("\n" + ui.cyan(ui.RULE))
    verdict_txt = f"{n_match}/{n_checked} verdicts as expected"
    print(ui.bold(" RESULT  ") + (ui.green(verdict_txt) if n_match == n_checked else ui.red(verdict_txt))
          + ui.dim(f"   ·   {len(jobs)} kernels verified in parallel in {wall:.0f} s"))
    if len(goods) > 1:
        spread = (max(goods) - min(goods)) / min(goods) * 100
        print(ui.dim(f" Timing stability: same kernel on {len(goods)} GPUs → "
                     + ", ".join(f"{g:.1f}" for g in goods) + f" µs (spread {spread:.1f}%)"))
    print(ui.cyan(ui.RULE))

    out = HERE.parent / "results" / "sanity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"wall_s": wall, "results": results}, indent=2, default=str))
