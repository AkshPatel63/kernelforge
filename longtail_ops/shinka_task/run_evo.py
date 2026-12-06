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
forward pass, so every microsecond matters. Your kernels are timed on __GPU_DESC__, fp32 inputs and outputs.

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

MSDA_SYS_MSG = """You are a world-class GPU kernel engineer. You optimize ONE function, `forward`, that implements
multi-scale deformable attention sampling (MSDeformAttn, Deformable DETR), the core op of the deformable encoders /
decoders in Grounding DINO, Mask2Former, Deformable DETR and RT-DETR. Hugging Face transformers runs it in pure
PyTorch (a per-level F.grid_sample loop), where it takes 26-32% of a Grounding DINO / Mask2Former forward pass. Your
kernels are timed on __GPU_DESC__, fp32 inputs and outputs.

Exact semantics (the reference is the Hugging Face function):
    forward(value, spatial_shapes, sampling_locations, attention_weights) -> out
    value: (N, S, H, D) float32 contiguous, S = sum over levels of h_l * w_l (levels concatenated along S, each level
        stored row-major: index start_l + y * w_l + x); spatial_shapes: a Python tuple of L (h_l, w_l) int pairs;
    sampling_locations: (N, Lq, H, L, P, 2) float32 contiguous, normalised (x, y) per level, usually in [0, 1] but
        8-25% of the samples fall outside; attention_weights: (N, Lq, H, L, P) float32 contiguous (softmax over L*P).
    out: NEW float32 tensor (N, Lq, H*D):
        out[n, q, h*D + d] = sum_{l, p} attention_weights[n,q,h,l,p] * bilinear(value level l, head h, channel d,
                                                                             at sampling_locations[n,q,h,l,p])
    bilinear = F.grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False):
        px = x * w_l - 0.5, py = y * h_l - 0.5; x0 = floor(px), y0 = floor(py); the 4 taps (x0|x0+1, y0|y0+1) with
        weights (1-lx|lx) * (1-ly|ly), lx = px - x0; a tap outside the level contributes 0.
    Memory layout facts (verified): value element (n, s, h, d) is at ((n*S + s)*H + h)*D + d, so the D channels of
    one tap are D contiguous floats; all L*P locations (2 floats each) and weights of one (n, q, h) row are contiguous.
Must be correct for ANY N, Lq, H, D, L, P >= 1 and any level sizes (also 1x1 levels, D not a power of two, Lq != S);
hidden shapes you never see are checked with several input distributions (no locality, samples exactly on pixel
centres / borders, far outside, larger values). Tolerance: rtol=atol=5e-4 elementwise and relative L2 error <= 1e-5
vs the fp32 reference, so reduced-precision arithmetic (fp16, coarse fixed point) will fail.

Performance facts: the best known implementation is the Deformable DETR authors' hand-written CUDA kernel (2020; one
thread per output channel, bilinear weights recomputed per channel). Your combined_score is your speedup over it,
total time over three real shapes: Grounding DINO encoder (N=1, levels (100,167),(50,84),(25,42),(13,21), Lq=S=22223,
H=8, D=32, P=4), Mask2Former pixel decoder (levels (25,42),(50,84),(100,168), Lq=S=22050) and Grounding DINO decoder
(Lq=900, same levels as the encoder). Score > 1.0 means you beat that kernel. The op is gather-bound: per call there
are Lq*H*L*P*4 taps of D floats (11.4M taps = 1.5 GB of gathered reads for the encoder shape) out of a 23 MB value
tensor, so cache behaviour matters far more than raw HBM bandwidth. In the encoder shapes query q sits at feature
location q (levels concatenated, row-major) and samples within a few pixels of its own position on every level, so
neighbouring queries read neighbouring value rows. The feedback shows per-shape times.

Starting point: the parent program is a CORRECT fused Triton kernel (one program = BR (query, head) rows x D
channels, weights computed once per row). Reuse its verified index math. Directions worth exploring: launch
configuration (rows per program, num_warps), processing all H heads of a query in one program, making loads
unmasked by clamping indices and zeroing weights instead of masking, skipping or cheapening out-of-range taps,
loading the two horizontally adjacent taps as one contiguous read (x0 and x0+1 are 1 position apart = H*D floats),
reordering loops for locality, fewer integer multiplies in address computation, and specialising on shape via
constexprs. Prefer focused, well-reasoned changes over rewriting everything. Explain the idea in one line in the
`# IDEA:` comment at the top.

Rules: allowed imports are torch, triton (incl. triton.language), math, functools, typing, itertools, collections,
dataclasses, enum. No file/network access, no eval/exec/getattr, no CUDA streams. Caching small constant metadata
(e.g. a per-level table keyed on spatial_shapes) is allowed; caching anything derived from the tensor inputs is not
(inputs are refreshed in place between timed calls and the last output is re-verified). Do not modify the inputs.
Keep everything inside the EVOLVE-BLOCK and keep the `forward` signature.
"""

GPU_DESC = {
    "H100": "an NVIDIA H100 SXM (Hopper sm_90, 132 SMs, 3.35 TB/s HBM3, 50 MB L2)",
    "B200": "an NVIDIA B200 (Blackwell sm_100, 148 SMs, ~8 TB/s HBM3e; much more bandwidth than an H100, so launch "
            "overhead, latency hiding and occupancy matter even more)",
    "A100": "an NVIDIA A100 80GB (Ampere sm_80, 108 SMs, 2.0 TB/s HBM2e, 40 MB L2)",
    "L4": "an NVIDIA L4 (Ada sm_89, 58 SMs, only 300 GB/s GDDR6, 48 MB L2; a cheap inference GPU where DRAM bandwidth "
          "is scarce and the L2 cache is large relative to it)",
}
RETARGET_NOTE = """
NOTE: the parent program was evolved and tuned for an NVIDIA H100. You are now optimizing it for a DIFFERENT GPU
(see above). Launch configuration, tile sizes, number of warps, work per thread and the choice between register /
shared-memory / L2-resident strategies that were best on the H100 are probably not best here; re-tune them for this
GPU and look for GPU-specific opportunities.
"""

# problem -> (system message, initial program)
TASKS = {
    "bigvgan_act": (TASK_SYS_MSG, "initial.py"),
    "msdeform_attn": (MSDA_SYS_MSG, "initial_msdeform_attn.py"),
}


def run(cfg: dict, results_dir: str) -> dict:
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    import llm_arms

    llm_arms.install()
    os.environ["LLM_CALL_LOG"] = os.path.join(results_dir, "llm_calls.jsonl")
    os.makedirs(results_dir, exist_ok=True)
    sys_msg, init_program = TASKS[cfg.get("problem", "bigvgan_act")]
    gpu = cfg.get("gpu", "H100").split(",")[0]
    sys_msg = sys_msg.replace("__GPU_DESC__", GPU_DESC.get(gpu, GPU_DESC["H100"]))
    if cfg.get("init_program"):  # e.g. re-target the best H100 kernel to another GPU
        init_program = cfg["init_program"]
        sys_msg += RETARGET_NOTE
    models = [MODELS[m] for m in cfg.get("models", ["deepseek", "kimi_low", "kimi_high"])]
    evo = EvolutionConfig(
        task_sys_msg=sys_msg,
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
        init_program_path=init_program,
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
