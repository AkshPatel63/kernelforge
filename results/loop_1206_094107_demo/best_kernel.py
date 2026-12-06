import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(X, R, W, H, OUT,
                              M, stride, N, eps,
                              BLOCK_N: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * ROWS
    rows = row0 + tl.arange(0, ROWS)          # (ROWS,)
    cols = tl.arange(0, BLOCK_N)              # (BLOCK_N,)
    rmask = rows < M
    cmask = cols < N
    mask = rmask[:, None] & cmask[None, :]

    offs = rows[:, None] * stride + cols[None, :]

    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + offs, mask=mask, other=0.0).to(tl.float32)
    h = (x + r).to(tl.bfloat16)               # bf16-rounded residual add
    tl.store(H + offs, h, mask=mask)

    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=1) / N         # fp32 stats, per row
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (hf * rstd[:, None]).to(tl.bfloat16).to(tl.float32)

    w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
    tl.store(OUT + offs, (y * w[None, :]).to(tl.bfloat16), mask=mask)


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    n_rows, n_cols = x.shape
    h = torch.empty_like(x)
    out = torch.empty_like(x)
    BLOCK_N = triton.next_power_of_2(n_cols)

    if n_rows <= 32:
        ROWS, warps = 1, 4
    elif n_rows <= 256:
        ROWS, warps = 2, 4
    elif n_rows <= 2048:
        ROWS, warps = 4, 4
    else:
        ROWS, warps = 4, 8

    grid = (triton.cdiv(n_rows, ROWS),)
    _fused_add_rmsnorm_kernel[grid](
        x, residual, weight, h, out, n_rows, x.stride(0), n_cols, eps,
        BLOCK_N=BLOCK_N, ROWS=ROWS, num_warps=warps, num_stages=1,
    )
    return h, out
