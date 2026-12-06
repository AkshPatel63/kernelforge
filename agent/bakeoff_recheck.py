"""Researcher bake-off: which open model (via Modal Model APIs) is the best kernel researcher?

For each research-loop run given (one per model/variant), takes its top-N kernels and re-times them ALL
side by side with eager, torch.compile and the hand-written seed on G separate H100s (shuffled, R reps),
then prints one row per researcher: correctness stats from the loop + verified speed of its best kernel.

Run: python agent/bakeoff_recheck.py results/loop_A results/loop_B ... [--top 2 --gpus 3 --reps 5]
"""
import argparse
import json
import statistics
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
SIZES = ("16", "4096")


def load_run(d):
    cands = [json.loads(l) for l in open(d / "candidates.jsonl")]
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    label = summ.get("tag") or ("deepseek-think" if "184948" in d.name else d.name)
    work = [c for c in cands if c["round"] > 0]
    stats = {
        "label": label, "model": summ.get("model"), "dir": d.name,
        "kernels": len(work),
        "correct": sum(c["result"]["status"] == "ok" for c in work),
        "verdicts": summ.get("verdicts"),
        "tokens_out": sum(((c.get("llm") or {}).get("tokens_out") or 0) for c in work),
        "llm_s_median": statistics.median([c.get("llm_s", 0) for c in work]) if work else None,
        "wall_s": summ.get("total_wall_s"),
    }
    return label, cands, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--gpus", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    finalists, run_stats, seed_code = [], {}, None
    for r in args.runs:
        label, cands, stats = load_run(Path(r))
        run_stats[label] = stats
        seed_code = seed_code or next(c["code"] for c in cands if c["candidate_id"] == "r0-seed")
        top = sorted([c for c in cands if c.get("score") and c["round"] > 0], key=lambda c: -c["score"])[:args.top]
        stats["finalists"] = [f"{label}/{c['candidate_id']}" for c in top]
        finalists += [(f"{label}/{c['candidate_id']}", c["code"]) for c in top]
    finalists.append(("seed", seed_code))
    print(f"{len(finalists)} kernels x {args.gpus} H100s x {args.reps} reps (shuffled, side by side)\n")

    compare = modal.Function.from_name("kf-evaluator", "compare")
    runs = [r for r in compare.starmap([(finalists, args.reps, s) for s in range(args.gpus)])
            if r.get("status") != "wrong_gpu"]
    rejected = {k: v for r in runs for k, v in r["rejected"].items()}
    if rejected:
        print("REJECTED on re-check:", rejected)

    def verified(name, s):
        sp = [r["speedup_vs_compile"][name][s] for r in runs if name in r["speedup_vs_compile"]]
        us = [r["stats"][name][s]["median_us"] for r in runs if name in r["stats"]]
        return (round(statistics.median(us), 2), round(statistics.median(sp), 3), min(sp), max(sp)) if sp else None

    print(f"{'researcher':18s} {'correct':>8s} {'tok out':>8s} {'llm s':>6s} {'wall s':>7s} | best kernel: "
          f"{'us@4096':>8s} {'x_comp':>7s} {'range':>13s} | {'us@16':>6s} {'x_comp':>7s}")
    table = {}
    for label, st in run_stats.items():
        best = None
        for name in st["finalists"]:
            v = verified(name, "4096")
            if v and (best is None or v[1] > best[1][1]):
                best = (name, v, verified(name, "16"))
        table[label] = {**st, "best": best}
        if best:
            n, v4, v16 = best
            print(f"{label:18s} {st['correct']:>3d}/{st['kernels']:<4d} {st['tokens_out']:>8d} {st['llm_s_median']:>6.0f} "
                  f"{st['wall_s'] or 0:>7.0f} | {v4[0]:>15.2f} {v4[1]:>7.3f} {v4[2]:.3f}-{v4[3]:.3f} | {v16[0]:>6.2f} {v16[1]:>7.3f}")
        else:
            print(f"{label:18s} {st['correct']:>3d}/{st['kernels']:<4d} {st['tokens_out']:>8d}   (no verified kernel)")
    for ref in ("torch_compile", "seed", "eager"):
        v4, v16 = verified(ref, "4096"), verified(ref, "16")
        print(f"{'  ' + ref:18s} {'':>8s} {'':>8s} {'':>6s} {'':>7s} | {v4[0]:>15.2f} {v4[1]:>7.3f} {'':>13s} | {v16[0]:>6.2f} {v16[1]:>7.3f}")
    print("\ncorrect = verified-correct kernels in the loop; llm s = median seconds per model call;"
          " x_comp = torch.compile time / kernel time on the same GPU (median over GPUs, range = min-max)")

    out = ROOT / "results" / "bakeoff_recheck.json"
    out.write_text(json.dumps({"table": table, "runs": runs}, indent=2, default=str))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
