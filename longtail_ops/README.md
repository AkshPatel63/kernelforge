# Long-tail ops: BigVGAN activation and deformable attention

LLM evolution (ShinkaEvolve as mutation engine, UCB bandit over DeepSeek V4.1 Flash / Kimi K3.1 Pro) of Triton kernels,
with our own evaluator on Modal GPUs. Open `demo/index.html` for the charts (search progress, end-to-end bars) and audio samples.

## Final kernels

| File | Op | GPU | vs expert kernel | vs torch.compile max-autotune |
|---|---|---|---|---|
| `kernels/final_h100_bigvgan.py` | BigVGAN v2 Activation1d (up ×2 → SnakeBeta → low-pass ↓2), fp32 | H100 | 5.18× vs NVIDIA CUDA kernel | 14.7× |
| `kernels/final_b200_bigvgan.py` | same, re-tuned starting from the H100 kernel | B200 | 3.94× (H100 kernel: 3.57×) | 17.3× |
| `kernels/msda1_gen181_snapshot.py` | MSDeformAttn forward (Grounding DINO / Mask2Former shapes), fp32 | H100 | 3.39× vs Deformable-DETR CUDA kernel | ~24× |

The BigVGAN launchers split batches so B×C may exceed the CUDA grid limit. This was checked up to 98k rows against the reference.

## End to end (median forward, final kernels)

| Model | eager | torch.compile | expert kernel | ours (+ compile) |
|---|---|---|---|---|
| BigVGAN v2 24 kHz, 10 s speech, H100 | 81.0 ms | 51.7 ms | 30.5 ms (NVIDIA) | **18.8 ms** |
| same, B200 | 62.5 ms | 45.1 ms | 19.0 ms | **11.5 ms** |
| Grounding DINO tiny, 800×1333, H100 | 71.7 ms | 62.3 ms | 47.3 ms (2020 CUDA + compile) | **47.0 ms** |
| Mask2Former Swin-T, 800×1333, H100 | 44.1 ms | 31.1 ms | 24.1 ms (2020 CUDA + compile) | **22.6 ms** |

Raw JSON: `triage/results/e2e_final_h100_*.json`, `e2e_b200best_*.json`, `e2e_msda_final_gen181_*.json`.

## Reproduce

```bash
modal deploy modal_app.py
modal run modal_app.py::evaluate_file --problem bigvgan_act --path kernels/final_h100_bigvgan.py      # op, all baselines
modal run modal_app.py::e2e --kernel kernels/final_h100_bigvgan.py --tag x --models nvidia/bigvgan_v2_24khz_100band_256x
modal run modal_app.py::e2e_msda --kernel kernels/msda1_gen181_snapshot.py --tag x --batches 1
modal run modal_app.py::bigbatch --kernel kernels/final_h100_bigvgan.py                             # B×C > 65535
python3 launch_shinka.py ...   # search (see launch_shinka.py --help); python3 status.py <tag>; python3 watch.py <tag>
python3 demo/build_demo.py     # rebuild demo/index.html from run databases + results
```

Needs a Modal secret `autoresearch-llm` with the Model API key. Search cost: real Modal billing was about 1.5–2× the LLM cost logged locally.
Total spend for all runs was about $142.
