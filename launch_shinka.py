"""Start a detached ShinkaEvolve run on the deployed Modal app (closing the laptop does not stop it).

    python launch_shinka.py --tag noah-main --generations 300 --gpu H100 --llm-budget 60
    python launch_shinka.py --tag smoke --generations 8 --max-eval-jobs 4 --wait
Results: Modal Volume autoresearch-results -> shinka/<tag>/ (synced every minute).
"""
import argparse
import json

import modal

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--problem", default="bigvgan_act")
ap.add_argument("--gpu", default="H100", help="H100 | A100 | L4, or comma list to score across GPUs")
ap.add_argument("--generations", type=int, default=200)
ap.add_argument("--models", default="deepseek,kimi_low,kimi_high")
ap.add_argument("--llm-budget", type=float, default=60.0)
ap.add_argument("--islands", type=int, default=4)
ap.add_argument("--max-eval-jobs", type=int, default=12)
ap.add_argument("--max-proposal-jobs", type=int, default=14)
ap.add_argument("--init-program", default="", help="file in shinka_task/ to start from (default: the problem's seed)")
ap.add_argument("--wait", action="store_true")
a = ap.parse_args()
cfg = dict(tag=a.tag, problem=a.problem, gpu=a.gpu, generations=a.generations, models=a.models.split(","),
           llm_budget_usd=a.llm_budget, islands=a.islands, max_eval_jobs=a.max_eval_jobs,
           max_proposal_jobs=a.max_proposal_jobs, init_program=a.init_program)
fn = modal.Function.from_name("autoresearch-kernels", "run_shinka")
call = fn.spawn(cfg)
print(json.dumps(cfg), "\nfunction call:", call.object_id)
if a.wait:
    print(call.get())
