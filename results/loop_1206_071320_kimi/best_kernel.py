import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(
    X, R, W, H, OUT,
    n_rows, eps,
    ROWS: tl.constexpr,
    EVEN: tl.constexpr,
):
    N: tl.constexpr = 1024
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, N)
    offsets = rows[:, None] * N + cols[None, :]

    # Bring the weight load into the memory-latency shadow of x/residual.
    w = tl.load(W + cols)

    if EVEN:
        x = tl.load(X + offsets).to(tl.float32)
        r = tl.load(R + offsets).to(tl.float32)
    else:
        mask = rows[:, None] < n_rows
        x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R + offsets, mask=mask, other=0.0).to(tl.float32)

    # Round the residual sum to bf16 before computing normalization statistics.
    h = (x + r).to(tl.bfloat16)
    hf = h.to(tl.float32)

    if EVEN:
        tl.store(H + offsets, h)
    else:
        tl.store(H + offsets, h, mask=mask)

    var = tl.sum(hf * hf, axis=1) / N
    rstd = tl.rsqrt(var + eps)

    # PyTorch rounds the normalized value to bf16 before applying the weight.
    y = (hf * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    out = (y * w.to(tl.float32)[None, :]).to(tl.bfloat16)

    if EVEN:
        tl.store(OUT + offsets, out)
    else:
        tl.store(OUT + offsets, out, mask=mask)


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    m = x.shape[0]
    h = torch.empty_like(x)
    out = torch.empty_like(x)

    if m <= 32:
        rows_per_cta = 1
        num_warps = 1
    else:
        rows_per_cta = 4
        num_warps = 4

    grid = ((m + rows_per_cta - 1) // rows_per_cta,)
    _fused_add_rmsnorm_kernel[grid](
        x, residual, weight, h, out,
        m, eps,
        ROWS=rows_per_cta,
        EVEN=(m % rows_per_cta == 0),
        num_warps=num_warps,
    )
    return h, out
