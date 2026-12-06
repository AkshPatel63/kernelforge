"""Run configuration and cost constants. Must stay free of heavy imports (no torch)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

# Modal list prices in USD per second (from Modal's published rate card as summarised by
# third parties in Nov 2026; double-check at modal.com/pricing before trusting a budget).
GPU_USD_PER_S = {
    "T4": 0.000164,
    "L4": 0.000222,
    "A10": 0.000306,
    "L40S": 0.000542,
    "A100-40GB": 0.000583,
    "A100": 0.000694,
    "A100-80GB": 0.000694,
    "H100": 0.001097,
    "H200": 0.001261,
    "B200": 0.001736,
}
# CPU + memory are billed on top of the GPU; this factor is a rough allowance, not a measurement.
CPU_MEM_OVERHEAD = 1.15


def gpu_rate(gpu: str) -> float:
    """USD/second for a Modal GPU string such as 'H100!' or 'A100-80GB'."""
    key = gpu.split(":")[0].rstrip("!+")
    return GPU_USD_PER_S.get(key, GPU_USD_PER_S["H100"])


@dataclass
class RunConfig:
    problem: str
    tag: str = "run"                 # groups the runs of one experiment / teammate
    owner: str = "me"                # shown in the report (who ran this)
    strategy: str = "evo"            # "evo" (rank-weighted top-k parents) | "greedy" (always best)
    rounds: int = 40
    n_candidates: int = 8            # candidates per round, evaluated in parallel on Modal
    top_k: int = 5
    explore_prob: float = 0.15       # chance a parent is the seed program (restart)
    patience: int = 12               # stop after this many rounds without a new best
    budget_usd: float = 30.0         # cap on estimated Modal GPU spend for this run
    llm_budget_usd: float = 0.0      # 0 = no cap on LLM spend
    target_speedup: float = 0.0      # stop early once reached (0 = off)
    eval_gpu: str = "L4"             # only used for cost estimation; the real GPU is set in modal_app.py
    iters: int = 50                  # timing iterations per shape during search
    warmup: int = 10
    verify_iters: int = 200          # iterations for the final re-verification of the top candidates
    timeout_s: int = 300             # hard limit for one candidate evaluation
    compile_mode: str = "default"    # torch.compile mode for the baseline ("max-autotune-no-cudagraphs" is stricter)
    temp_lo: float = 0.6
    temp_hi: float = 1.0
    llm_concurrency: int = 8
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})
