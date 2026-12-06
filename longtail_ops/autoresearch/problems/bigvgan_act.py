"""BigVGAN v2 anti-aliased SnakeBeta activation (alias-free Activation1d).

The hot op chain of NVIDIA's BigVGAN v2 vocoder (used by TTS stacks such as IndexTTS and Seed-VC): every
AMP residual block applies  upsample x2 (12-tap Kaiser-sinc, replicate pad) -> SnakeBeta -> low-pass +
downsample x2 (12-tap). bigvgan_v2_24khz_100band_256x runs it 109 times per forward pass; on an H100 it is
~2/3 of the vocoder's GPU time under torch.compile and ~43% even with NVIDIA's own fused CUDA kernel.

Baselines timed by the evaluator: eager PyTorch (BigVGAN's torch path), torch.compile (default and
max-autotune) and NVIDIA's hand-written CUDA kernel (alias_free_activation/cuda, use_cuda_kernel=True).
Numerics: fp32, as BigVGAN ships.
"""
import math

import torch

from .base import Problem


def reference(x, up_filter, down_filter, alpha_log, beta_log):
    """BigVGAN Activation1d(SnakeBeta(alpha_logscale=True)), up/down ratio 2, kernel size 12.
    x: (B, C, T) fp32; up_filter, down_filter: (1, 1, 12) fp32; alpha_log, beta_log: (C,) fp32. Returns (B, C, T)."""
    import torch.nn.functional as F

    C = x.shape[1]
    # UpSample1d(ratio=2, kernel_size=12): pad=5, pad_left=pad_right=15
    u = F.pad(x, (5, 5), mode="replicate")
    u = 2.0 * F.conv_transpose1d(u, up_filter.expand(C, -1, -1), stride=2, groups=C)
    u = u[..., 15:-15]
    # SnakeBeta with log-scale parameters: u + 1/(beta + 1e-9) * sin(u * alpha)^2
    alpha = torch.exp(alpha_log)[None, :, None]
    beta = torch.exp(beta_log)[None, :, None]
    u = u + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(u * alpha), 2)
    # DownSample1d(ratio=2, kernel_size=12) = LowPassFilter1d(stride=2): replicate pad (5, 6)
    u = F.pad(u, (5, 6), mode="replicate")
    return F.conv1d(u, down_filter.expand(C, -1, -1), stride=2, groups=C)


def kaiser_sinc_filter1d(cutoff=0.25, half_width=0.3, kernel_size=12):
    """Same filter BigVGAN builds for ratio 2 (cutoff=0.5/2, half_width=0.6/2)."""
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    A = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    beta = 0.1102 * (A - 8.7) if A > 50.0 else (0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21.0) if A >= 21.0 else 0.0)
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False, dtype=torch.float64)
    time = torch.arange(-half_size, half_size, dtype=torch.float64) + 0.5
    f = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    f = f / f.sum()
    return f.view(1, 1, kernel_size).float()


def make_inputs(shape, gen, device, dtype, dist):
    B, C, T = shape["B"], shape["C"], shape["T"]
    x = torch.randn((B, C, T), generator=gen, device=device, dtype=torch.float32)
    if dist == "wide":
        x = x * 5.0
    elif dist == "outlier":
        mask = torch.rand((B, C, T), generator=gen, device=device) < 1e-3
        x = torch.where(mask, x * 50.0, x)
    elif dist != "normal":
        raise ValueError(dist)
    filt = kaiser_sinc_filter1d().to(device)
    alpha_log = 0.5 * torch.randn(C, generator=gen, device=device)
    beta_log = 0.5 * torch.randn(C, generator=gen, device=device)
    return x.to(dtype), filt.clone(), filt.clone(), alpha_log, beta_log


def bytes_moved(shape) -> int:
    """Minimum DRAM traffic: read x once, write the output once (fp32)."""
    return 8 * shape["B"] * shape["C"] * shape["T"]


def _nvidia_cuda_kernel():
    """NVIDIA's fused CUDA kernel from the BigVGAN repo (pre-built in the evaluation image)."""
    import sys

    sys.path.insert(0, "/opt/BigVGAN")
    from alias_free_activation.cuda import load

    ext = load.load()
    return lambda x, up, down, a, b: ext.forward(x, up, down, a, b)


def _compile_max_autotune():
    return torch.compile(reference, dynamic=False, mode="max-autotune-no-cudagraphs")


SEED_SRC = '''\
# IDEA: baseline, BigVGAN's own PyTorch path (pad -> depthwise conv_transpose -> SnakeBeta -> pad -> depthwise conv)
import torch
import torch.nn.functional as F


def forward(x, up_filter, down_filter, alpha_log, beta_log):
    C = x.shape[1]
    u = F.pad(x, (5, 5), mode="replicate")
    u = 2.0 * F.conv_transpose1d(u, up_filter.expand(C, -1, -1), stride=2, groups=C)
    u = u[..., 15:-15]
    alpha = torch.exp(alpha_log)[None, :, None]
    beta = torch.exp(beta_log)[None, :, None]
    u = u + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(u * alpha), 2)
    u = F.pad(u, (5, 6), mode="replicate")
    return F.conv1d(u, down_filter.expand(C, -1, -1), stride=2, groups=C)
'''

# Per-stage activation shapes of bigvgan_v2_24khz_100band_256x for 10 s of audio (937 mel frames),
# upsample rates [4,4,2,2,2,2], channels 1536 -> 768 ... 24. Each stage runs 18 activations.
SHAPES_DEV = [
    {"B": 1, "C": 768, "T": 3748},
    {"B": 1, "C": 384, "T": 14992},
    {"B": 1, "C": 192, "T": 29984},
    {"B": 1, "C": 96, "T": 59968},
    {"B": 1, "C": 48, "T": 119936},
    {"B": 1, "C": 24, "T": 239872},
]

PROBLEM = Problem(
    name="bigvgan_act",
    title="BigVGAN v2 anti-aliased SnakeBeta activation (upsample x2 -> SnakeBeta -> downsample x2)",
    description=(
        "Alias-free activation of NVIDIA's BigVGAN v2 vocoder, applied 109 times per forward pass. Per channel: "
        "replicate-pad the input by 5, upsample x2 with a 12-tap Kaiser-sinc filter (depthwise transposed conv, "
        "stride 2, times 2.0, crop 15 on each side), apply SnakeBeta u + 1/(exp(beta_log)+1e-9) * sin(u*exp(alpha_log))^2, "
        "replicate-pad by (5, 6) and low-pass + downsample x2 with a 12-tap filter (depthwise conv, stride 2). "
        "Output length equals input length. All fp32. The filters are the same fixed Kaiser-sinc taps every call "
        "(shape (1,1,12)), alpha_log/beta_log are per-channel. The whole chain is memory-bound: the minimum is one "
        "read of x and one write of the output; the 2x upsampled intermediate never needs to touch DRAM. "
        "The current best known implementation is NVIDIA's hand-written fused CUDA kernel; your score is the "
        "speedup over it (summed time over all stage shapes), measured in the same container."
    ),
    reference=reference,
    make_inputs=make_inputs,
    seed_src=SEED_SRC,
    shapes_dev=SHAPES_DEV,
    shapes_heldout=[
        {"B": 2, "C": 512, "T": 1001},     # 44 kHz-model-like channels, odd length, batch 2
        {"B": 1, "C": 24, "T": 48001},     # 2 s of the last stage, odd length
        {"B": 3, "C": 96, "T": 7777},
        {"B": 1, "C": 1536, "T": 333},     # wide and short
        {"B": 1, "C": 7, "T": 131},        # tiny and odd
    ],
    small_dev=[{"B": 1, "C": 8, "T": 64}],
    small_heldout=[{"B": 2, "C": 5, "T": 37}],
    dtype_cuda="float32",
    dists=("normal", "wide", "outlier"),
    runtime_share=None,  # to be filled from the full-model / IndexTTS profile
    notes="score = speedup vs nvidia_cuda (sum over dev shapes)",
    tol=(1e-3, 1e-3, 1e-4),
    bytes_moved=bytes_moved,
    extra_baselines={"nvidia_cuda": _nvidia_cuda_kernel, "compile_max_autotune": _compile_max_autotune},
    score_baseline="nvidia_cuda",
)
