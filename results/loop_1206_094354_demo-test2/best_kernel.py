import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(X, R, W, H, OUT, stride, N, eps,
                              ROWS: tl.constexpr, BLOCK: tl.constexpr,
                              EXACT: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    base = rows[:, None] * stride + cols[None, :]

    if EXACT:
        x = tl.load(X + base, eviction_policy="evict_first").to(tl.float32)
        r = tl.load(R + base, eviction_policy="evict_first").to(tl.float32)
        h = (x + r).to(tl.bfloat16)
        tl.store(H + base, h)

        hf = h.to(tl.float32)
        var = tl.sum(hf * hf, axis=1) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        y = (hf * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        w = tl.load(W + cols).to(tl.float32)
        tl.store(OUT + base, (y * w[None, :]).to(tl.bfloat16))
    else:
        mask_c = cols < N
        mask = mask_c[None, :]
        x = tl.load(X + base, mask=mask, other=0.0,
                    eviction_policy="evict_first").to(tl.float32)
        r = tl.load(R + base, mask=mask, other=0.0,
                    eviction_policy="evict_first").to(tl.float32)
        h = (x + r).to(tl.bfloat16)
        tl.store(H + base, h, mask=mask)

        hf = h.to(tl.float32)
        var = tl.sum(hf * hf, axis=1) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        y = (hf * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        w = tl.load(W + cols, mask=mask_c, other=0.0).to(tl.float32)
        tl.store(OUT + base, (y * w[None, :]).to(tl.bfloat16), mask=mask)


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    n_rows, n_cols = x.shape
    h = torch.empty_like(x)
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(n_cols)
    exact = (BLOCK == n_cols)

    if n_rows >= 1024:
        ROWS, nw, ns = 4, 4, 1
    elif n_rows >= 64:
        ROWS, nw, ns = 2, 4, 1
    else:
        ROWS, nw, ns = 1, 4, 1

    grid = (triton.cdiv(n_rows, ROWS),)
    _fused_add_rmsnorm_kernel[grid](
        x, residual, weight, h, out, x.stride(0), n_cols, eps,
        ROWS=ROWS, BLOCK=BLOCK, EXACT=exact, num_warps=nw, num_stages=ns,
    )
    return h, out
