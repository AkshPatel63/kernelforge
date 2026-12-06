"""Modal app: GPU evaluation fan-out + detached research orchestrators.

    modal run modal_app.py::smoke                       # 1) verify setup: baselines for every problem
    modal run --detach modal_app.py::main \\
        --problems rmsnorm_residual,adaln_modulate      # 2) run both problems side by side
    modal run modal_app.py::evaluate_file --problem rmsnorm_residual --path my_kernel.py   # a hand-written kernel

Environment (read when YOU run the command, on your machine):
    EVAL_GPU   GPU for candidate evaluation. Default L4 (cheap). Use 'H100!' for final numbers
               ('!' stops Modal from silently upgrading H100 -> H200, which would change timings).
    MAX_GPUS   max parallel GPU containers (default 8) = your parallelism AND your burn rate.

How Modal is used here (this is the story for the judges):
    * evaluate_remote  - one GPU container per candidate, fanned out with Function.map
    * run_research     - the whole research loop runs ON Modal, detached: close your laptop and it keeps going
    * Volume           - every run's archive/summary is persisted; the dashboard reads it live
    * Secret           - the LLM key never touches the containers' image
"""
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal  # noqa: E402

APP_NAME = "autoresearch-kernels"
EVAL_GPU = os.environ.get("EVAL_GPU", "L4")
MAX_GPUS = int(os.environ.get("MAX_GPUS", "8"))
RESULTS = "/results"
SEED = "@seed"  # candidate_src placeholder: "use the problem's seed program"

app = modal.App(APP_NAME)
results_vol = modal.Volume.from_name("autoresearch-results", create_if_missing=True)
# Create once:  modal secret create autoresearch-llm LLM_BASE_URL=... LLM_API_KEY=... LLM_MODEL=...
# NO_LLM=1 skips the secret so `smoke` / `evaluate_file` work before the LLM API is configured.
llm_secrets = [] if os.environ.get("NO_LLM") == "1" else [modal.Secret.from_name("autoresearch-llm")]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")  # Triton and torch.compile compile small C helpers at runtime
    .pip_install("torch==2.15.0", "numpy", "openai")  # pinned: the version the first smoke run floated to
    .add_local_python_source("autoresearch")
)


@app.function(
    image=image, gpu=EVAL_GPU, timeout=900, max_containers=MAX_GPUS, scaledown_window=60, retries=1,
)
def evaluate_remote(job: dict) -> dict:
    """Evaluate one candidate (or a baseline) on a GPU. `job` = kwargs of evaluator.evaluate_isolated."""
    from autoresearch.evaluator import evaluate_isolated

    if job.get("candidate_src") == SEED:  # resolved here so the laptop does not need torch
        from autoresearch.problems import get_problem

        job = {**job, "candidate_src": get_problem(job["problem"]).seed_src}
    return evaluate_isolated(**job)


@app.function(
    image=image, secrets=llm_secrets, volumes={RESULTS: results_vol}, timeout=8 * 3600, cpu=2.0,
)
def run_research(cfg_dict: dict) -> dict:
    """The entire research loop for ONE problem, running detached on Modal (CPU container)."""
    from autoresearch.backends import ModalBackend
    from autoresearch.config import RunConfig
    from autoresearch.llm import LLM
    from autoresearch.loop import ResearchLoop
    from autoresearch.problems import get_problem

    cfg = RunConfig.from_dict(cfg_dict)
    out_dir = f"{RESULTS}/runs/{cfg.tag}/{cfg.problem}"
    loop = ResearchLoop(
        get_problem(cfg.problem), cfg, LLM.from_env(), ModalBackend(evaluate_remote), out_dir,
        on_round=results_vol.commit,
    )
    return loop.run()


@app.local_entrypoint()
def smoke(problems: str = ""):
    """Cheap end-to-end check of your Modal setup: seed program vs eager vs torch.compile on the GPU."""
    from autoresearch.problems import list_problem_names

    names = [p for p in (problems.split(",") if problems else list_problem_names()) if p]
    jobs = [dict(problem=n, candidate_src=SEED, measure_compile=True, iters=50, warmup=10) for n in names]
    t = time.time()
    for n, r in zip(names, list(evaluate_remote.map(jobs))):
        print(f"\n== {n}: ok={r['ok']} stage={r['stage']} gpu={r.get('gpu')} torch={r.get('torch')} triton={r.get('triton')}")
        if not r["ok"]:
            print(r["error"])
            continue
        for row in r["per_shape"]:
            comp = f"{row['compile_ms']:.4f}" if row.get("compile_ms") else f"n/a ({row.get('compile_error', '')[:80]})"
            print(f"   {row['key']:<28} eager {row['eager_ms']:.4f} ms | compile {comp} ms")
    print(f"\nsmoke test took {time.time() - t:.0f}s on {EVAL_GPU}")


@app.local_entrypoint()
def evaluate_file(problem: str, path: str):
    """Evaluate a hand-written kernel file against a problem (same checks as the agent faces)."""
    src = Path(path).read_text()
    r = evaluate_remote.remote(dict(problem=problem, candidate_src=src, measure_compile=True, iters=200, warmup=20))
    print(f"ok={r['ok']} stage={r['stage']}")
    if r["ok"]:
        for row in r["per_shape"]:
            print(f"  {row['key']:<28} eager {row['eager_ms']:.4f} | compile {row['compile_ms']} | yours {row['cand_ms']:.4f} ms")
        print(f"speedup vs eager {r['speedup_vs_eager']:.2f}x, vs compile {r['speedup_vs_compile']}")
    else:
        print(r["error"])


@app.local_entrypoint()
def main(
    problems: str = "rmsnorm_residual,adaln_modulate",
    owner: str = "me",
    tag: str = "",
    strategy: str = "evo",
    rounds: int = 40,
    n_candidates: int = 8,
    budget_usd: float = 30.0,
    llm_budget_usd: float = 0.0,
    target_speedup: float = 0.0,
    wait: bool = True,
):
    """Launch one detached research run per problem; they all share the GPU pool and run side by side."""
    from autoresearch.config import RunConfig
    from autoresearch.problems import list_problem_names

    names = [p.strip() for p in problems.split(",") if p.strip()]
    unknown = [p for p in names if p not in list_problem_names()]
    if unknown:
        raise SystemExit(f"unknown problems {unknown}; available: {list_problem_names()}")
    tag = tag or f"{owner}-{time.strftime('%m%d-%H%M')}-{uuid.uuid4().hex[:4]}"
    calls = {}
    for p in names:
        cfg = RunConfig(
            problem=p, tag=tag, owner=owner, strategy=strategy, rounds=rounds, n_candidates=n_candidates,
            budget_usd=budget_usd, llm_budget_usd=llm_budget_usd, target_speedup=target_speedup, eval_gpu=EVAL_GPU,
        )
        calls[p] = run_research.spawn(cfg.to_dict())
        print(f"started {p}: tag={tag} gpu={EVAL_GPU} max_gpus={MAX_GPUS} budget=${budget_usd}")
    print(f"\nresults volume: autoresearch-results  ->  runs/{tag}/<problem>/summary.json")
    print("live view:  modal deploy dashboard.py   (then open the URL it prints)")
    print(f"download:   modal volume get autoresearch-results runs/{tag} ./results/{tag}\n")
    if wait:
        for p, c in calls.items():
            s = c.get()
            b = s.get("best") or {}
            print(f"{p}: best {b.get('score')}x (stop: {s.get('stop_reason')}), GPU ${s['costs']['gpu_usd']}, LLM ${s['costs']['llm_usd']}")
