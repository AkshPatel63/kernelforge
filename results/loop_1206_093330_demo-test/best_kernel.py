import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(X, R, W, H, OUT,
                              stride, M, N, eps,
                              ROWS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * ROWS
    rows = row0 + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    mask_n = cols < N
    mask = (rows[:, None] < M) & mask_n[None, :]

    offs = rows[:, None] * stride + cols[None, :]
    cols_c = tl.max_contiguous(tl.multiple_of(cols, BLOCK), BLOCK)

    x = tl.load(X + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r = tl.load(R + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    h = (x + r).to(tl.bfloat16)
    tl.store(H + offs, h, mask=mask)

    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (hf * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + cols_c, mask=mask_n, other=0.0, eviction_policy="evict_last").to(tl.float32)
    tl.store(OUT + offs, (y * w[None, :]).to(tl.bfloat16), mask=mask)


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    n_rows, n_cols = x.shape
    h = torch.empty_like(x)
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(n_cols)

    if n_rows >= 2048:
        ROWS, warps, stages = 4, 8, 3
    elif n_rows >= 256:
        ROWS, warps, stages = 2, 4, 2
    else:
        ROWS, warps, stages = 1, 4, 1

    grid = (triton.cdiv(n_rows, ROWS),)
    _fused_add_rmsnorm_kernel[grid](
        x, residual, weight, h, out,
        x.stride(0), n_rows, n_cols, eps,
        ROWS=ROWS, BLOCK=BLOCK, num_warps=warps, num_stages=stages,
    )
    return h, out
