"""Block until a Shinka run plateaus, hits its LLM budget or a time limit; prints a short log.

    python3 watch.py msda1 --stall-min 35 --max-min 150 --max-usd 38
"""
import argparse
import re
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--stall-min", type=float, default=35)
ap.add_argument("--max-min", type=float, default=150)
ap.add_argument("--max-usd", type=float, default=38)
ap.add_argument("--cancel", default="", help="function call id to cancel when a stop condition is reached")
a = ap.parse_args()
t0 = time.time()
best, t_best = 0.0, time.time()
while True:
    out = subprocess.run(["python3", "status.py", a.tag], capture_output=True, text=True).stdout
    m, c, n = re.search(r"best score ([\d.]+)", out), re.search(r"total \$([\d.]+)", out), re.search(r"Programs evaluated: (\d+)", out)
    score, usd = (float(m.group(1)) if m else 0.0), (float(c.group(1)) if c else 0.0)
    if score > best + 1e-4:
        best, t_best = score, time.time()
    el, stall = (time.time() - t0) / 60, (time.time() - t_best) / 60
    print(f"[{time.strftime('%H:%M')}] evaluated {n.group(1) if n else '?'} best {best:.3f} llm ${usd:.2f} stalled {stall:.0f} min", flush=True)
    if stall >= a.stall_min or el >= a.max_min or usd >= a.max_usd:
        print("stop condition reached:", "plateau" if stall >= a.stall_min else "time" if el >= a.max_min else "budget", flush=True)
        if a.cancel:
            subprocess.run(["python3.11", "-c", f"import modal; modal.FunctionCall.from_id('{a.cancel}').cancel()"])
            print("cancelled", a.cancel, flush=True)
        break
    time.sleep(300)
