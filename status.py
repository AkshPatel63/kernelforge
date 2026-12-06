"""Live status of a Shinka run from the Modal Volume: per-arm LLM stats and per-model search results.

    python3 status.py val1            (needs the `modal` CLI; downloads shinka/<tag> to /tmp/shinka_status/<tag>)
"""
import collections
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time

tag = sys.argv[1]
dst = f"/tmp/shinka_status/{tag}"
shutil.rmtree(dst, ignore_errors=True)
os.makedirs(dst, exist_ok=True)
for f in ("programs.sqlite", "llm_calls.jsonl", "run_cfg.json"):
    subprocess.run(["modal", "volume", "get", "autoresearch-results", f"shinka/{tag}/{f}", dst + "/", "--force"],
                   capture_output=True)

cfg = json.load(open(f"{dst}/run_cfg.json")) if os.path.exists(f"{dst}/run_cfg.json") else {}
if cfg.get("synced_at"):
    print(f"last sync {time.time() - cfg['synced_at']:.0f}s ago")

calls = [json.loads(l) for l in open(f"{dst}/llm_calls.jsonl")] if os.path.exists(f"{dst}/llm_calls.jsonl") else []
print(f"\nLLM calls: {len(calls)}, total ${sum(c['usd'] for c in calls):.2f}")
by = collections.defaultdict(list)
for c in calls:
    by[(c["arm"].split("/")[-1], c["attempt"])].append(c)
print(f"  {'arm':<34}{'n':>4}{'ok%':>6}{'trunc':>6}{'think':>8}{'out':>8}{'s':>7}{'$/call':>8}")
for (arm, att), cs in sorted(by.items()):
    ok = sum(1 for c in cs if c["content_chars"] > 0 and c["finish"] == "stop")
    trunc = sum(1 for c in cs if c["finish"] == "length")
    med = lambda k: statistics.median(c[k] for c in cs)
    print(f"  {arm + (' (fallback)' if att else ''):<34}{len(cs):>4}{100 * ok / len(cs):>5.0f}%{trunc:>6}"
          f"{med('think'):>8.0f}{med('tout'):>8.0f}{med('s'):>7.0f}{sum(c['usd'] for c in cs) / len(cs):>8.3f}")

db = f"{dst}/programs.sqlite"
if os.path.exists(db):
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    rows = list(c.execute("select generation, correct, combined_score, metadata, island_idx from programs"))
    per = collections.defaultdict(lambda: [0, 0, 0.0])
    best = (0.0, None)
    for r in rows:
        m = json.loads(r["metadata"] or "{}")
        model = (m.get("model_name") or "seed").split("@")[0].split("/")[-1]
        per[model][0] += 1
        if r["correct"]:
            per[model][1] += 1
            per[model][2] = max(per[model][2], r["combined_score"] or 0)
            if (r["combined_score"] or 0) > best[0]:
                best = (r["combined_score"], r["generation"])
    print(f"\nPrograms evaluated: {len(rows)}  best score {best[0]:.4f} (gen {best[1]})")
    for model, (n, ok, b) in sorted(per.items()):
        print(f"  {model:<34} evaluated {n:>3}  correct {ok:>3}  best {b:.4f}")
    fails = c.execute("select count(*) from attempt_log where status='failed'").fetchone()[0]
    print(f"Failed proposal attempts (no usable patch): {fails}")
