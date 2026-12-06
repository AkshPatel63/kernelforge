# Hand-written reference Triton kernel: one program per row (token), whole row in registers.
# Subtle bug: off-by-one mask, last column never written or counted. Expected verdict: incorrect
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(X, R, W, H, OUT, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N - 1  # BUG: off by one
    base = row * stride

    x = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + base + cols, mask=mask, other=0.0).to(tl.float32)
    h = (x + r).to(tl.bfloat16)                      # residual add, rounded like PyTorch bf16
    tl.store(H + base + cols, h, mask=mask)

    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=0) / N                # statistics in fp32
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (hf * rstd).to(tl.bfloat16).to(tl.float32)   # HF casts back to bf16 before the weight
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + base + cols, (y * w).to(tl.bfloat16), mask=mask)


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    n_rows, n_cols = x.shape
    h = torch.empty_like(x)
    out = torch.empty_like(x)
    _fused_add_rmsnorm_kernel[(n_rows,)](
        x, residual, weight, h, out, x.stride(0), n_cols, eps,
        BLOCK=triton.next_power_of_2(n_cols), num_warps=4,
    )
    return h, out
