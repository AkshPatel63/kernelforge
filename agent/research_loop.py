"""The autoresearch loop.

Each round:
  1. K DeepSeek calls run in parallel. Each sees the research state (best kernel so far, every past
     attempt and its measured result, last round's errors) and a different focus, and writes ONE kernel.
  2. As soon as a kernel is written it is judged on its own Modal H100 (correctness, anti-cheat, timing).
  3. The referee's numbers (never the model's claims) pick the best kernel.
Round 0 measures the seed kernel (our hand-written one) so everything starts from a verified baseline.

Score (--rank prefill, the default) = speedup vs torch.compile at B*T=4096, measured on the same GPU.
Decode (B*T=16) is launch-bound, so kernels can't beat torch.compile there and single-run decode timings
are noisy; it is still checked for correctness. --rank both = geometric mean of both sizes (earlier runs).

Prereq: modal deploy evaluator/modal_app.py
Run:    python agent/research_loop.py --rounds 3 --k 6
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import MODEL, SYSTEM_PROMPT, TASK_PROMPT, THINK_BRIEFLY, chat, extract  # noqa: E402
import ui  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZES = ("16", "4096")
evaluate = modal.Function.from_name("kf-evaluator", "evaluate")

# Each parallel call gets a different focus, so one round explores different ideas.
FOCUSES = [
    "Small B*T (decode, M=16): minimize latency; launch overhead and per-program work dominate here.",
    "Large B*T (prefill, M=4096): maximize memory bandwidth (tile shape, rows per program, occupancy).",
    "Tune launch parameters: num_warps, num_stages, rows per program, possibly chosen by M.",
    "Memory access pattern: load/store vectorization, eviction/cache hints, fewer passes over memory.",
    "Instruction-level: cheaper math and casts, fewer conversions, while keeping the exact semantics.",
    "Free choice: your single best idea to beat the current best at BOTH sizes.",
]


RANK = "prefill"  # set from --rank in main()


def score(result):
    if result.get("status") != "ok":
        return None
    sp = result["speedup"]["torch_compile"]
    if RANK == "prefill":
        return round(sp["4096"], 4)
    return round(math.exp(sum(math.log(sp[s]) for s in SIZES) / len(SIZES)), 4)


def _last_line(text, n=300):
    text = (text or "").strip()
    return text.splitlines()[-1][:n] if text else ""


def research_state(history, best):
    lines = ["## Research state"]
    if best:
        r = best["result"]
        lines += [
            f"Best VERIFIED kernel so far: {best['candidate_id']} (score {best['score']}; score = "
            + ("speedup vs torch.compile at M=4096 (prefill), the size where kernel work pays off"
               if RANK == "prefill" else "geometric mean of speedup vs torch.compile at M=16 and M=4096")
            + "; >1 means faster than torch.compile).",
            *[f"- M={s}: {r['timing'][s]['median_us']} us  (torch.compile {r['baselines']['torch_compile']['timing'][s]['median_us']} us"
              f", speedup x{r['speedup']['torch_compile'][s]})" for s in SIZES],
            "```python", best["code"].strip(), "```",
        ]
    lines += ["", "All previous attempts (measured by the referee):",
              "| id | hypothesis | verdict | us@16 | us@4096 | score |", "|---|---|---|---|---|---|"]
    for h in history[-30:]:
        r = h["result"]
        t = r.get("timing") or {}
        lines.append(f"| {h['candidate_id']} | {(h['hypothesis'] or '-')[:140]} | {r['status']} | "
                     f"{t.get('16', {}).get('median_us', '-')} | {t.get('4096', {}).get('median_us', '-')} | "
                     f"{h['score'] if h['score'] is not None else '-'} |")
    last_round = max((h["round"] for h in history), default=0)
    fails = [h for h in history if h["round"] == last_round and h["result"]["status"] != "ok"]
    if fails:
        lines += ["", "Errors from the last round (learn from these):"]
        lines += [f"- {h['candidate_id']} [{h['result']['status']}]: {_last_line(h['result'].get('error'))}" for h in fails]
    return "\n".join(lines)


def run_candidate(round_no, idx, k, state_text, thinking_mode="auto"):
    cid = f"r{round_no}-c{idx + 1}"
    focus = FOCUSES[idx % len(FOCUSES)]
    prompt = (f"{TASK_PROMPT}\n\n{state_text}\n\n## Your assignment (candidate {idx + 1} of {k} this round)\n"
              f"Focus: {focus}\nPropose an idea that is DIFFERENT from the hypotheses already tried. "
              "Building on the best kernel is fine. The kernel must stay correct for every M.\n\n"
              f"{THINK_BRIEFLY}")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    entry = {"round": round_no, "candidate_id": cid, "focus": focus}
    t0 = time.time()
    answer, reasoning, info = "", "", {}
    # Try with thinking; if it produced no code (usually: reasoned until the token cap), retry without thinking.
    modes = (False,) if thinking_mode == "off" else (True, False)
    for thinking in modes:
        try:
            answer, reasoning, info = chat(messages, thinking=thinking)
        except Exception as e:  # rate limit / API error: record it, don't kill the round
            answer, reasoning, info = "", "", {"error": repr(e), "thinking": thinking}
        if extract(answer)[1]:
            break
        entry.setdefault("failed_llm_calls", []).append(info)
    entry.update(llm=info, reasoning=reasoning, answer=answer)
    entry["hypothesis"], entry["code"] = extract(answer)
    entry["llm_s"] = round(time.time() - t0, 1)

    if not entry["code"]:
        entry["result"] = {"status": "no_code", "error": info.get("error") or "no ```python block in reply"}
    else:
        t1 = time.time()
        try:
            entry["result"] = evaluate.remote(entry["code"], cid)
        except Exception as e:
            entry["result"] = {"status": "infra_error", "error": repr(e)}
        entry["eval_s"] = round(time.time() - t1, 1)
    entry["score"] = score(entry["result"])
    return entry


def print_candidate(e, new_best=False):
    """One live line per verified/rejected kernel, plus its idea or error underneath."""
    r = e["result"]
    mark, label = ui.verdict(r["status"])
    cid = f"{e['candidate_id']:8s}"
    line = f"  {mark} {ui.bold(cid)} {label}"
    if r["status"] == "ok":
        t, sp = r["timing"], r["speedup"]["torch_compile"]
        x = sp["4096"]
        xs = f"{x:.2f}× vs torch.compile"
        xs = ui.green(xs) if x >= 1.0 else ui.dim(xs)
        line += (f" decode {t['16']['median_us']:5.1f} µs   prefill {t['4096']['median_us']:5.1f} µs   {xs}")
        if new_best:
            line += "   " + ui.magenta("★ new best")
        print(line)
        print(f"             {ui.dim('idea: ' + ui.clip(e['hypothesis'], 90))}")
    else:
        print(line + " " + ui.red(ui.short_error(r.get("error"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--thinking", choices=["auto", "off"], default="auto",
                    help="auto: think, fall back to no-thinking if no code; off: never think")
    ap.add_argument("--rank", choices=["prefill", "both"], default="prefill",
                    help="what 'best' means: prefill speedup (default) or geomean of both sizes")
    ap.add_argument("--tag", default="", help="label for the run directory, e.g. the model name")
    ap.add_argument("--seed", default=str(ROOT / "evaluator" / "kernels" / "known_good.py"))
    args = ap.parse_args()
    global RANK
    RANK = args.rank

    run_dir = ROOT / "results" / f"loop_{time.strftime('%m%d_%H%M%S')}{'_' + args.tag if args.tag else ''}"
    run_dir.mkdir(parents=True)
    log_path = run_dir / "candidates.jsonl"
    t_start = time.time()
    model_short = MODEL.split("/")[-1]
    ui.banner("KernelForge · autonomous GPU-kernel research on Modal", [
        ("Researcher", f"{model_short}  (Modal Model APIs, thinking {args.thinking})"),
        ("Verifier", "every kernel compiled, checked for correctness and cheating, timed on its own Modal H100"),
        ("Target", "residual-add + RMSNorm from Qwen3  (C = 1024, bf16)  vs  eager PyTorch and torch.compile"),
        ("Budget", f"{args.rounds} rounds × {args.k} kernels"),
    ])

    # Round 0: measure the seed so the agent starts from a verified, measured kernel.
    print(f"\n{ui.bold('ROUND 0')}  {ui.dim('starting point: our hand-written kernel')}")
    seed_code = Path(args.seed).read_text()
    seed = {"round": 0, "candidate_id": "r0-seed", "hypothesis": "hand-written baseline: 1 row per program",
            "code": seed_code, "result": evaluate.remote(seed_code, "r0-seed")}
    seed["score"] = score(seed["result"])
    history, best, curve = [seed], (seed if seed["score"] else None), []
    print_candidate(seed)
    with open(log_path, "a") as f:
        f.write(json.dumps(seed, default=str) + "\n")
    curve.append({"round": 0, "best_id": seed["candidate_id"], "best_score": seed["score"],
                  "elapsed_s": round(time.time() - t_start, 1)})

    for rnd in range(1, args.rounds + 1):
        t_round = time.time()
        state_text = research_state(history, best)
        print(f"\n{ui.bold(f'ROUND {rnd}')}  {ui.dim(f'{args.k} kernels written in parallel by {model_short}, each verified on its own H100 …')}")
        entries = []
        with ThreadPoolExecutor(max_workers=args.k) as pool:
            futures = [pool.submit(run_candidate, rnd, i, args.k, state_text, args.thinking) for i in range(args.k)]
            for fut in as_completed(futures):          # print each kernel the moment it is verified
                e = fut.result()
                entries.append(e)
                new_best = e["score"] is not None and (best is None or e["score"] > best["score"])
                if new_best:
                    best = e
                print_candidate(e, new_best)
        entries.sort(key=lambda e: int(e["candidate_id"].split("-c")[1]))
        history += entries
        with open(log_path, "a") as f:
            for e in entries:
                f.write(json.dumps(e, default=str) + "\n")

        n_ok = sum(e["result"]["status"] == "ok" for e in entries)
        b = best["result"]
        print(ui.dim(f"  ─ round {rnd}: {n_ok}/{args.k} verified · {time.time() - t_round:.0f} s · best so far ")
              + ui.bold(best["candidate_id"]) + ui.dim(": prefill ")
              + ui.bold(f"{b['timing']['4096']['median_us']} µs")
              + ui.dim(f" vs torch.compile {b['baselines']['torch_compile']['timing']['4096']['median_us']} µs"))
        curve.append({"round": rnd, "best_id": best["candidate_id"], "best_score": best["score"],
                      "n_ok": n_ok, "round_s": round(time.time() - t_round, 1),
                      "elapsed_s": round(time.time() - t_start, 1)})

    statuses = {}
    for h in history[1:]:
        statuses[h["result"]["status"]] = statuses.get(h["result"]["status"], 0) + 1
    summary = {
        "model": MODEL, "thinking": args.thinking, "tag": args.tag, "rank": args.rank, "rounds": args.rounds, "k": args.k, "total_wall_s": round(time.time() - t_start, 1),
        "candidates": len(history) - 1, "verdicts": statuses,
        "gpu_eval_seconds": round(sum(h["result"].get("eval_seconds", 0) or 0 for h in history), 1),
        "llm_tokens_out": sum((h.get("llm") or {}).get("tokens_out") or 0 for h in history),
        "curve": curve,
        "best": {k: best[k] for k in ("candidate_id", "hypothesis", "score", "code")} | {
            "timing": best["result"]["timing"], "speedup": best["result"]["speedup"],
            "baselines": {n: b["timing"] for n, b in best["result"]["baselines"].items() if "timing" in b}},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (run_dir / "best_kernel.py").write_text(best["code"])
    n_total = len(history) - 1
    n_ok = statuses.get("ok", 0)
    rejected = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in statuses.items() if k != "ok") or "none"
    r = best["result"]
    print("\n" + ui.cyan(ui.RULE))
    print(ui.bold(" RESULT") + ui.dim(f"   {n_total} kernels in {summary['total_wall_s']:.0f} s · ")
          + ui.green(f"{n_ok} verified") + ui.dim(" · rejected: ") + (ui.red(rejected) if rejected != "none" else ui.dim("none")))
    print(f" {ui.dim('Best kernel')} {ui.bold(best['candidate_id'])}  {ui.dim(ui.clip(best['hypothesis'], 80))}")
    for s, name in (("4096", "prefill (B·T = 4096)"), ("16", "decode  (B·T = 16)  ")):
        x_c, x_e = r["speedup"]["torch_compile"][s], r["speedup"]["eager"][s]
        if s == "16":  # launch-bound: a single-run speedup vs torch.compile here is noise, not a result
            xc = ui.dim("≈ torch.compile (launch-bound; tie in our side-by-side re-check)")
        else:
            xc = f"{x_c:.2f}× vs torch.compile"
            xc = ui.green(xc) if x_c >= 1.0 else ui.dim(xc)
        print(f"   {name}  {ui.bold(f'{r['timing'][s]['median_us']:5.1f} µs')}   "
              f"{x_e:.1f}× vs eager PyTorch   " + xc)
    print(ui.dim(f" Logs: {run_dir.relative_to(ROOT)}/  (every kernel, its idea, code and verdict)"))
    print(ui.cyan(ui.RULE))


if __name__ == "__main__":
    main()
