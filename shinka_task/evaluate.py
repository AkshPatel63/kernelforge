"""Shinka evaluator: thin client. Sends the candidate to our hardened GPU evaluator on Modal and writes
metrics.json / correct.json in Shinka's format.

    python evaluate.py --program_path initial.py --results_dir out/

Env: EVAL_APP (deployed Modal app), EVAL_GPU (H100 | A100 | L4, comma list = time on several GPUs),
     EVAL_PROBLEM (problem name in autoresearch/problems).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import modal


def _call(app: str, gpu: str, problem: str, src: str) -> dict:
    fn = modal.Function.from_name(app, f"evaluate_{gpu}")
    try:
        return fn.remote(dict(problem=problem, candidate_src=src, baselines="nvidia_cuda",
                              iters=50, warmup=10, timeout_s=600))
    except Exception as e:  # infra problems must not look like candidate bugs forever
        return {"ok": False, "stage": "infra", "error": f"Modal call failed: {type(e).__name__}: {str(e)[:400]}"}


def _feedback(r: dict, gpu: str) -> str:
    lines = [f"[{gpu} / {r.get('gpu')}] per stage shape (lower ms is better):"]
    for row in r.get("per_shape", []):
        nv = row.get("nvidia_cuda_ms")
        lines.append(
            f"  {row['key']}: yours {row['cand_ms']:.4f} ms | NVIDIA CUDA kernel {nv:.4f} ms | eager PyTorch "
            f"{row['eager_ms']:.4f} ms | yours reaches {row.get('cand_pct_bw', '?')}% of the HBM bandwidth roofline"
            if nv else f"  {row['key']}: yours {row['cand_ms']:.4f} ms | eager {row['eager_ms']:.4f} ms")
    if r.get("total_speedup_vs_nvidia_cuda"):
        lines.append(f"Total: {r['cand_total_ms']:.3f} ms vs NVIDIA {r['nvidia_cuda_total_ms']:.3f} ms "
                     f"-> speedup {r['total_speedup_vs_nvidia_cuda']:.3f}x (score)")
    return "\n".join(lines)


def main(program_path: str, results_dir: str):
    os.makedirs(results_dir, exist_ok=True)
    app = os.environ.get("EVAL_APP", "autoresearch-kernels")
    gpus = [g.strip() for g in os.environ.get("EVAL_GPU", "H100").split(",") if g.strip()]
    problem = os.environ.get("EVAL_PROBLEM", "bigvgan_act")
    src = Path(program_path).read_text()

    t0 = time.time()
    results = {g: _call(app, g, problem, src) for g in gpus}  # sequential per GPU type; cheap ones first
    wall = time.time() - t0
    json.dump(results, open(Path(results_dir) / "eval_raw.json", "w"), indent=1)

    first = results[gpus[0]]
    ok = all(r.get("ok") for r in results.values())
    error = "" if ok else next(r.get("error", "") for r in results.values() if not r.get("ok"))
    public, private, fb = {}, {"eval_wall_s": round(wall, 1)}, []
    speedups = []
    for g, r in results.items():
        if not r.get("ok"):
            continue
        s = r.get("total_speedup_vs_nvidia_cuda")
        if s:
            speedups.append(s)
        public[f"{g}_speedup_vs_nvidia"] = round(s, 4) if s else None
        public[f"{g}_speedup_vs_eager"] = round(r.get("total_speedup_vs_eager") or 0, 3)
        public[f"{g}_total_ms"] = round(r["cand_total_ms"], 4)
        private[f"{g}_per_shape"] = r.get("per_shape")
        fb.append(_feedback(r, g))
    if ok and not speedups:
        ok, error = False, "NVIDIA baseline could not be timed (infra); not scoring this candidate."
    # geometric mean over GPU types: a kernel must be fast everywhere it is timed
    score = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if ok else 0.0
    metrics = {"combined_score": score, "public": public, "private": private,
               "text_feedback": "\n".join(fb) if ok else f"FAILED at stage '{first.get('stage')}': {error[:3000]}"}
    (Path(results_dir) / "correct.json").write_text(json.dumps({"correct": ok, "error": error[:4000]}, indent=2))
    (Path(results_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"correct={ok} score={score:.4f} wall={wall:.1f}s {error[:300]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", default="initial.py")
    ap.add_argument("--results_dir", default="results")
    a = ap.parse_args()
    main(a.program_path, a.results_dir)
