"""Fused residual-add + RMSNorm: runs twice per layer in every Llama/Qwen/Mistral-style block.

Starter problem to validate the pipeline. Once you have picked a real target (after profiling), copy
_template.py and describe that op instead.
"""
import torch

from .base import Problem, rand


def reference(x, residual, weight):
    """Returns (new_residual, normalized). x, residual: (B, S, H); weight: (H,)."""
    h = x + residual
    hf = h.float()
    inv_rms = torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)
    out = (hf * inv_rms).to(h.dtype) * weight
    return h, out


def make_inputs(shape, gen, device, dtype, dist):
    B, S, H = shape["B"], shape["S"], shape["H"]
    x = rand((B, S, H), gen, device, dtype, dist)
    residual = rand((B, S, H), gen, device, dtype, dist)
    weight = (1.0 + 0.1 * torch.randn(H, generator=gen, device=device)).to(dtype)
    return x, residual, weight


SEED_SRC = '''\
# IDEA: baseline, plain PyTorch ops
import torch


def forward(x, residual, weight):
    h = x + residual
    hf = h.float()
    inv_rms = torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)
    out = (hf * inv_rms).to(h.dtype) * weight
    return h, out
'''

PROBLEM = Problem(
    name="rmsnorm_residual",
    title="Fused residual add + RMSNorm",
    description=(
        "Pre-norm transformer blocks compute h = x + residual and then RMSNorm(h) * weight. In eager "
        "PyTorch this is 6+ separate memory-bound kernels; fused it is one read of x and residual "
        "and one write of h and out. Returns both the new residual stream and the normalized output."
    ),
    reference=reference,
    make_inputs=make_inputs,
    seed_src=SEED_SRC,
    shapes_dev=[
        {"B": 4, "S": 2048, "H": 4096},   # prefill
        {"B": 64, "S": 1, "H": 4096},     # decode
        {"B": 8, "S": 512, "H": 8192},
    ],
    shapes_heldout=[
        {"B": 3, "S": 777, "H": 3000},    # nothing divisible by a power of two
        {"B": 1, "S": 1, "H": 4097},
        {"B": 2, "S": 513, "H": 5120},
    ],
    small_dev=[{"B": 2, "S": 16, "H": 256}],
    small_heldout=[{"B": 3, "S": 5, "H": 300}, {"B": 1, "S": 1, "H": 129}],
)
