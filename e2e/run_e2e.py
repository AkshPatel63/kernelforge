"""Run the whole-model test on N separate H100s and print a summary.

Run from the repo root:  python e2e/run_e2e.py [--gpus 2 --reps 5 --kernel r2-c6]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from e2e.modal_e2e import app, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--kernel", default="r2-c6", help="candidate id from the latest research-loop run")
    args = ap.parse_args()

    loop_dir = sorted(p for p in (ROOT / "results").glob("loop_*") if (p / "candidates.jsonl").exists())[-1]
    cands = {json.loads(l)["candidate_id"]: json.loads(l) for l in open(loop_dir / "candidates.jsonl")}
    kernels = {"seed_kernel": (ROOT / "evaluator/kernels/known_good.py").read_text(),
               "deepseek_kernel": cands[args.kernel]["code"]}
    print(f"DeepSeek kernel: {args.kernel} from {loop_dir.name} | {args.gpus} H100s x {args.reps} reps")

    t0 = time.time()
    with app.run():
        results = list(run.starmap([(kernels, args.reps)] * args.gpus))
    results = [r for r in results if r.get("status") == "ok"]
    print(f"done in {time.time() - t0:.0f}s on {len(results)} H100s\n")

    r0 = results[0]
    print("Kernel re-check inside model container:", r0["kernel_checks"])
    print("\nCORRECTNESS vs hf_eager (GPU 1):")
    for n, c in r0["correctness"].items():
        print(f"  {n:16s} {c}")

    print("\nPERFORMANCE (median over GPUs of per-GPU medians)")
    print(f"  {'variant':16s} {'prefill ms':>10s} {'prefill tok/s':>14s} {'x':>6s}   {'decode tok/s':>12s} {'ms/step':>8s} {'x':>6s}   per-GPU x (prefill | decode)")
    for n in r0["perf"]:
        ps = [r["perf"][n] for r in results]
        med = lambda k: statistics.median(p[k] for p in ps)  # noqa: E731
        per_gpu = " ".join(f"{p['prefill_speedup']:.3f}|{p['decode_speedup']:.3f}" for p in ps)
        print(f"  {n:16s} {med('prefill_ms_B4xT1024'):10.2f} {med('prefill_tokens_per_s'):14.0f} {med('prefill_speedup'):6.3f}   "
              f"{med('decode_tokens_per_s'):12.0f} {med('decode_ms_per_step'):8.3f} {med('decode_speedup'):6.3f}   {per_gpu}")
    print("\nprefill = one forward pass, B=4 x T=1024; decode = generate B=16, 128 new tokens (prompt prefill subtracted)")
    print("\nGreedy continuation of 'The capital of France is':")
    for n, s in r0["samples"].items():
        print(f"  {n:16s} {s[:110]!r}")

    out = ROOT / "results" / f"e2e_{time.strftime('%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"kernel": args.kernel, "loop": loop_dir.name, "results": results}, indent=2, default=str))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
