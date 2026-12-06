# KernelForge: autoresearch for GPU kernels on Modal

LLMs from **Modal Model APIs** (DeepSeek V4.1 Flash, Kimi K3.1 Pro) write Triton kernels. **Modal GPUs** (H100, B200)
act as the lab: every candidate runs in its own container through a strict referee, and the measured results go back
into the next prompt. A kernel counts only if it is re-verified on a fresh GPU and holds up inside the real model.

We ran this on three ops with two loops sharing one methodology:

| Op (model) | Loop | Baseline it has to beat | Op speedup | End to end, real model |
|---|---|---|---|---|
| BigVGAN v2 anti-aliased SnakeBeta activation (vocoder in F5-TTS, IndexTTS, Seed-VC, …) | `longtail_ops/` (evolutionary, ShinkaEvolve) | NVIDIA's hand-written CUDA kernel | **5.18×** on H100, **3.94×** on B200 (re-tuned) | Vocoder 10 s speech, H100: **18.8 ms** vs torch.compile 51.7 ms (**2.75×**) and NVIDIA kernel 30.5 ms (**1.63×**); waveform SNR 65.9 dB vs eager |
| Multi-scale deformable attention (Grounding DINO, Mask2Former) | `longtail_ops/` | Deformable-DETR authors' CUDA kernel (2020) | **3.39×** on H100 | Grounding DINO **1.32×**, Mask2Former **1.38×** vs HF + torch.compile; detections identical |
| Fused residual-add + RMSNorm (Qwen3-0.6B) | `agent/` + `evaluator/` (rounds of parallel candidates) | torch.compile, Liger | **1.06–1.08×** vs torch.compile at B·T=4096, tie at B·T=16 | Qwen3-0.6B prefill **6.5%** faster vs HF eager, 99.4% top-1 agreement |

**What the three results say together:** on mainstream ops that compilers already fuse well (RMSNorm), AI search ties
or edges torch.compile. The big wins are in the **long tail**: ops that torch.compile handles poorly and that only have
an old hand-written CUDA kernel, if any. There the loop beat the expert kernels by 3–5× within about an hour each.

## Methodology (shared rules)

- **Correctness first.** Wrong kernels are never timed. Each loop checks against a reference on held-out shapes the LLM never sees,
  several value distributions, and (RMSNorm loop) a profiler-based anti-cheat that rejects kernels calling PyTorch compute.
  The RMSNorm referee was itself validated on 6 planted good/buggy/cheating kernels.
- **Same-GPU baselines.** Eager, torch.compile (max-autotune for long-tail ops) and the vendor/expert kernel are timed in the same
  container; GPU type pinned with `H100!`.
- **Re-verification.** Finalists are re-timed on fresh GPUs (RMSNorm: 3 H100s × 5 shuffled reps; long-tail: fresh-container re-runs).
- **End to end.** Kernels are dropped into the real models (Qwen3-0.6B, BigVGAN v2, Grounding DINO, Mask2Former) and outputs compared.
- **Honest limits.** Decode for Qwen3 does not speed up (HF decode is CPU-bound). For detection, end-to-end time equals the 2020 CUDA kernel's
  once any fast kernel is used. Our gain there is that it needs no nvcc build. On B200, re-tuning adds about 10% at op level but barely moves the vocoder.

## How Modal is used

Model APIs provide the researcher LLMs. Each candidate runs on its own GPU container (`.map` fan-out, 6–16 in parallel). Detached runs
keep searching overnight on Modal while the laptop is closed. Volumes hold every program and LLM call, and the same code re-targets
H100 or B200 with `with_options(gpu=...)`. The long-tail loop evaluated 531 candidates (3.1 GPU-hours of evaluation).

## Repository layout

| Path | What |
|---|---|
| `evaluator/`, `agent/`, `e2e/`, `checks/`, `results/` | RMSNorm loop: referee, DeepSeek research loop, finalist re-check, Qwen3 end-to-end test |
| `longtail_ops/` | Long-tail loop: problems, hardened evaluator, Shinka task, final kernels, e2e scripts, demo page with charts and audio samples ([README](longtail_ops/README.md)) |
| `docs/TEAM_PLAN.md`, `CONTEXT.md` | Original plan and working notes |
