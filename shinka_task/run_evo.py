"""ShinkaEvolve configuration for the BigVGAN anti-aliased activation kernel. Called by modal_app.run_shinka."""
import os

BASE = "https://nmichels22--ep-{ep}-server.us-west.modal.direct/v1?api_key_env=MODAL_LLM_KEY"
# Bandit arms = (model, reasoning depth). The suffix is translated into API settings by llm_arms.py.
MODELS = {
    "deepseek": "local/deepseek-ai/DeepSeek-V4.1-Flash-1017@" + BASE.format(ep="deepseek-v4-1-flash-1017"),
    "kimi_low": "local/moonshotai/Kimi-K3.1-Pro:low@" + BASE.format(ep="kimi-k3-1-pro"),
    "kimi_high": "local/moonshotai/Kimi-K3.1-Pro:high@" + BASE.format(ep="kimi-k3-1-pro"),
}

TASK_SYS_MSG = """You are a world-class GPU kernel engineer. You optimize ONE function, `forward`, that implements the
anti-aliased SnakeBeta activation of NVIDIA's BigVGAN v2 vocoder (Activation1d). It runs 109 times per vocoder
forward pass, so every microsecond matters. Your kernels are timed on an NVIDIA H100 SXM (132 SMs, 3.35 TB/s HBM3,
50 MB L2), fp32 inputs and outputs.

Exact semantics (the reference, BigVGAN's PyTorch path):
    forward(x, up_filter, down_filter, alpha_log, beta_log) -> y
    x: (B, C, T) float32 contiguous; up_filter, down_filter: (1, 1, 12) float32 (fixed Kaiser-sinc taps, identical
    every call); alpha_log, beta_log: (C,) float32.
    1) u = replicate_pad(x, 5 left, 5 right); u = 2.0 * conv_transpose1d(u, up_filter per channel, stride=2, groups=C);
       u = u[..., 15:-15]                      -> length 2T (upsample x2)
    2) u = u + 1/(exp(beta_log[c]) + 1e-9) * sin(u * exp(alpha_log[c]))^2       (SnakeBeta)
    3) y = conv1d(replicate_pad(u, 5 left, 6 right), down_filter per channel, stride=2, groups=C)   -> length T
Return a NEW float32 tensor of shape (B, C, T). Must be correct for ANY B, C, T >= 1 (odd sizes, tiny sizes,
very long T); hidden test shapes you never see are checked, with several input value distributions (incl. large
values and outliers). Tolerance: rtol=atol=1e-3 elementwise and relative L2 error <= 1e-4 vs the fp32 reference.

Performance facts: the chain is memory-bound. The minimum DRAM traffic is one read of x and one write of y; the 2x
upsampled intermediate never needs to touch DRAM. The current best known implementation is NVIDIA's hand-written
fused CUDA kernel; your combined_score is your speedup over it (total time over the 6 real stage shapes
(B,C,T) = (1,768,3748) (1,384,14992) (1,192,29984) (1,96,59968) (1,48,119936) (1,24,239872)). Score > 1.0 means
you beat NVIDIA. The text feedback shows per-shape times and how close you are to the bandwidth roofline.

Starting point: the parent program is already a CORRECT fused Triton kernel (found by an earlier search round). Its
index math is verified; reuse it instead of re-deriving it:
  * upsampled sample n (0 <= n < 2T, after the 15-sample crop) = 2 * sum_{r=0..5} x[clamp(n//2 + 2 + (n&1) - r, 0, T-1)]
    * up_filter[2r + 1 - (n&1)]   (polyphase form: only 6 of the 12 taps touch each output; clamping = replicate pad)
  * output t = sum_{k=0..11} v[clamp(2t - 5 + k, 0, 2T-1)] * down_filter[k], where v = SnakeBeta(upsampled)
  * both filters are symmetric 12-tap Kaiser-sinc filters (up_filter == down_filter), identical every call.
Prefer focused, well-reasoned changes (tiling, memory layout/vectorization, keeping the intermediate in registers or
shared memory instead of a global scratch buffer, fewer barriers, launch configuration, fewer transcendental ops)
over rewriting everything from scratch. Explain the idea in one line in the `# IDEA:` comment at the top.

Rules: allowed imports are torch, triton (incl. triton.language), math, functools, typing, itertools, collections,
dataclasses, enum. No file/network access, no eval/exec/getattr, no CUDA streams, no caching of results between
calls (inputs are refreshed in place between timed calls and the last output is re-verified). Do not modify the
inputs. Keep everything inside the EVOLVE-BLOCK and keep the `forward` signature.
"""


def run(cfg: dict, results_dir: str) -> dict:
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    import llm_arms

    llm_arms.install()
    os.environ["LLM_CALL_LOG"] = os.path.join(results_dir, "llm_calls.jsonl")
    os.makedirs(results_dir, exist_ok=True)
    models = [MODELS[m] for m in cfg.get("models", ["deepseek", "kimi_low", "kimi_high"])]
    evo = EvolutionConfig(
        task_sys_msg=TASK_SYS_MSG,
        patch_types=["diff", "full", "cross"],
        patch_type_probs=[0.7, 0.2, 0.1],
        num_generations=cfg.get("generations", 200),
        max_patch_resamples=2,
        max_patch_attempts=2,
        job_type="local",
        language="python",
        llm_models=models,
        llm_dynamic_selection="ucb",
        llm_dynamic_selection_kwargs={"cost_aware_coef": cfg.get("cost_aware_coef", 0.5)},
        llm_kwargs={"temperatures": [0.3, 0.7, 1.0], "max_tokens": 64000},  # per-arm caps live in llm_arms.ARMS
        meta_rec_interval=cfg.get("meta_rec_interval", 12),
        meta_llm_models=[MODELS[cfg.get("meta_model", "kimi_low")]],
        embedding_model=None,
        init_program_path="initial.py",
        results_dir=results_dir,
        use_text_feedback=True,
        max_api_costs=cfg.get("llm_budget_usd", 60.0),
    )
    db = DatabaseConfig(
        db_path="evolution_db.sqlite",
        num_islands=cfg.get("islands", 4),
        archive_size=60,
        elite_selection_ratio=0.3,
        num_archive_inspirations=3,
        num_top_k_inspirations=2,
    )
    job = LocalJobConfig(eval_program_path="evaluate.py", time="00:20:00")
    runner = ShinkaEvolveRunner(
        evo_config=evo, job_config=job, db_config=db,
        max_evaluation_jobs=cfg.get("max_eval_jobs", 12),
        max_proposal_jobs=cfg.get("max_proposal_jobs", 14),
        max_db_workers=4,
    )
    runner.run()
    return {"tag": cfg["tag"], "results_dir": results_dir, "cwd": os.getcwd()}
