"""adaLN modulation (LayerNorm without affine, then per-sample shift/scale): the conditioning pattern in
DiT / Flux / SD3-style diffusion transformers, applied several times per block.

Starter problem for the second arm of the A/B run. Replace with a real target after triage.
"""
import torch

from .base import Problem, rand


def reference(x, shift, scale):
    """x: (B, N, D); shift, scale: (B, D) broadcast over the N tokens."""
    xf = x.float()
    mean = xf.mean(-1, keepdim=True)
    var = (xf - mean).pow(2).mean(-1, keepdim=True)
    xn = (xf - mean) * torch.rsqrt(var + 1e-6)
    out = xn * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
    return out.to(x.dtype)


def make_inputs(shape, gen, device, dtype, dist):
    B, N, D = shape["B"], shape["N"], shape["D"]
    x = rand((B, N, D), gen, device, dtype, dist)
    shift = rand((B, D), gen, device, dtype, "normal")
    scale = rand((B, D), gen, device, dtype, "normal")
    return x, shift, scale


SEED_SRC = '''\
# IDEA: baseline, plain PyTorch ops
import torch


def forward(x, shift, scale):
    xf = x.float()
    mean = xf.mean(-1, keepdim=True)
    var = (xf - mean).pow(2).mean(-1, keepdim=True)
    xn = (xf - mean) * torch.rsqrt(var + 1e-6)
    out = xn * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
    return out.to(x.dtype)
'''

PROBLEM = Problem(
    name="adaln_modulate",
    title="adaLN: LayerNorm + shift/scale modulation",
    description=(
        "Diffusion transformers condition every block on the timestep/text embedding through "
        "LayerNorm(x) * (1 + scale) + shift, with shift/scale per sample (B, D). Eager PyTorch runs "
        "this as ~10 elementwise/reduction kernels that each round-trip through HBM and upcast to fp32; "
        "a single fused kernel only needs one read of x and one write of the output."
    ),
    reference=reference,
    make_inputs=make_inputs,
    seed_src=SEED_SRC,
    shapes_dev=[
        {"B": 2, "N": 4608, "D": 3072},   # Flux-like: 4096 image + 512 text tokens
        {"B": 4, "N": 1024, "D": 1152},   # DiT-XL-like
        {"B": 1, "N": 16384, "D": 1536},  # long sequence
    ],
    shapes_heldout=[
        {"B": 3, "N": 1001, "D": 1000},
        {"B": 2, "N": 257, "D": 2560},
        {"B": 1, "N": 1, "D": 3073},
    ],
    small_dev=[{"B": 2, "N": 32, "D": 256}],
    small_heldout=[{"B": 3, "N": 7, "D": 300}, {"B": 1, "N": 1, "D": 129}],
)
