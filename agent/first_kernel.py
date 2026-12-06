"""Step 3: can DeepSeek write ONE correct fused add+RMSNorm kernel?

DeepSeek writes a kernel -> the deployed Modal evaluator judges it on an H100.
If it fails, the error goes back to DeepSeek and it gets another try (up to --attempts).

Prereq (once):  modal deploy evaluator/modal_app.py
Run:            python agent/first_kernel.py [--attempts 3]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import MODEL, SYSTEM_PROMPT, TASK_PROMPT, chat, extract  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
evaluate = modal.Function.from_name("kf-evaluator", "evaluate")


def feedback_for(result):
    """Turn an evaluator verdict into the next user message."""
    err = (result.get("error") or "")[-1500:]
    return (f"Your kernel was rejected. Verdict: {result['status']}.\n"
            f"Details:\n```\n{err}\n```\n"
            "Fix the problem. Reply in the same format: a HYPOTHESIS line, then one ```python block.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, default=3)
    args = ap.parse_args()

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": TASK_PROMPT}]
    log = {"model": MODEL, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "attempts": []}

    for attempt in range(1, args.attempts + 1):
        print(f"\n=== Attempt {attempt}: asking {MODEL} ...")
        answer, reasoning, info = chat(messages)
        hypothesis, code = extract(answer)
        print(f"    reply in {info['latency_s']}s ({info['tokens_out']} tokens out)")
        print(f"    HYPOTHESIS: {hypothesis}")

        entry = {"attempt": attempt, "hypothesis": hypothesis, "code": code, "llm": info,
                 "reasoning": reasoning, "answer": answer}
        if code is None:
            result = {"status": "no_code", "error": "No ```python code block found in your reply."}
        else:
            print("    judging on Modal H100 ...")
            t0 = time.time()
            result = evaluate.remote(code, f"deepseek_a{attempt}")
            entry["eval_wall_s"] = round(time.time() - t0, 1)
        entry["result"] = result
        log["attempts"].append(entry)

        print(f"    VERDICT: {result['status']}")
        if result["status"] == "ok":
            t, sp = result["timing"], result["speedup"]
            print(f"    max error   : {result['max_err_out']:.3g}")
            for m in ("16", "4096"):
                print(f"    M={m:>5}: {t[m]['median_us']:6.1f} us   "
                      f"vs eager x{sp['eager'][m]:.2f}   vs torch.compile x{sp['torch_compile'][m]:.2f}   "
                      f"vs liger x{sp['liger'][m]:.2f}")
            break
        print("    " + (result.get("error") or "").strip().splitlines()[-1][:200] if result.get("error") else "")
        messages += [{"role": "assistant", "content": answer},
                     {"role": "user", "content": feedback_for(result)}]

    out = ROOT / "results" / f"first_kernel_{time.strftime('%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(log, indent=2, default=str))
    print(f"\nSaved full log (prompts, reasoning, code, verdicts): {out}")


if __name__ == "__main__":
    main()
