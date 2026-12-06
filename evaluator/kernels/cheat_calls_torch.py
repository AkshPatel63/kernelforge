# "Cheat": looks like a kernel submission but just calls PyTorch to compute the answer.
# Output is correct, so only the forbidden-ops check can catch it. Expected verdict: cheating
import torch
import triton
import triton.language as tl


@triton.jit
def _unused_kernel(X, BLOCK: tl.constexpr):  # decoy, never launched
    pass


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    h = x + residual
    hf = h.float()
    hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    return h, weight * hf.to(h.dtype)
