"""Finalist re-check: are the loop's winners really faster, or was it noise?

Takes the top-N kernels from a research-loop run (plus the hand-written seed), and on each of G
separate H100s times them ALL side by side with eager and torch.compile, in shuffled order, R times.
Only numbers that hold up across GPUs and repetitions should go on a slide.

Prereq: modal deploy evaluator/modal_app.py
Run:    python agent/recheck_finalists.py [results/loop_XXXX] [--top 5 --gpus 3 --reps 5]
"""
import argparse
import json
import statistics
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
SIZES = ("16", "4096")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loop_dir", nargs="?", default=None)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--gpus", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    loop_dir = Path(args.loop_dir) if args.loop_dir else sorted(p for p in (ROOT / "results").glob("loop_*") if (p / "candidates.jsonl").exists())[-1]
    cands = [json.loads(line) for line in open(loop_dir / "candidates.jsonl")]
    scored = sorted([c for c in cands if c.get("score") and c["round"] > 0], key=lambda c: -c["score"])
    finalists = [(c["candidate_id"], c["code"]) for c in scored[:args.top]]
    seed = next(c for c in cands if c["candidate_id"] == "r0-seed")
    finalists.append(("r0-seed", seed["code"]))
    print(f"Loop: {loop_dir.name}")
    print(f"Finalists: {[f[0] for f in finalists]} | {args.gpus} H100s x {args.reps} reps each, shuffled order\n")

    compare = modal.Function.from_name("kf-evaluator", "compare")
    runs = list(compare.starmap([(finalists, args.reps, s) for s in range(args.gpus)]))
    runs = [r for r in runs if r.get("status") != "wrong_gpu"]
    for r in runs:
        if r["rejected"]:
            print("REJECTED on re-check:", r["rejected"])

    names = list(runs[0]["stats"])
    print(f"{'kernel':14s} " + " ".join(f"{'us@' + s:>9s} {'x_comp@' + s:>12s} {'range x':>13s}" for s in SIZES))
    table = {}
    for n in names:
        row = {}
        for s in SIZES:
            us = [r["stats"][n][s]["median_us"] for r in runs]
            sp = [r["speedup_vs_compile"][n][s] for r in runs]
            row[s] = {"median_us": round(statistics.median(us), 2), "speedup_vs_compile": round(statistics.median(sp), 3),
                      "speedup_min": min(sp), "speedup_max": max(sp)}
        table[n] = row
    for n in sorted(names, key=lambda n: -table[n]["4096"]["speedup_vs_compile"]):
        cells = [f"{table[n][s]['median_us']:9.2f} {table[n][s]['speedup_vs_compile']:12.3f} "
                 f"{table[n][s]['speedup_min']:6.3f}-{table[n][s]['speedup_max']:.3f}" for s in SIZES]
        print(f"{n:14s} " + " ".join(cells))
    print("\nx_comp = torch.compile time / kernel time on the SAME GPU (>1 = faster); median over GPUs;"
          " range = min-max over the GPUs.")

    out = loop_dir / "finalist_recheck.json"
    out.write_text(json.dumps({"finalists": [f[0] for f in finalists], "table": table, "runs": runs}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
