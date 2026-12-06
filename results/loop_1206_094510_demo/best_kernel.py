import torch
import triton
import triton.language as tl


@triton.jit
def _row_kernel(X, R, W, H, OUT, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    base = row * stride

    w = tl.load(W + cols)
    x = tl.load(X + base + cols, eviction_policy="evict_first")
    r = tl.load(R + base + cols, eviction_policy="evict_first")
    h = (x + r).to(tl.bfloat16)
    tl.store(H + base + cols, h)

    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=0) * (1.0 / N)
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (hf * rstd).to(tl.bfloat16)
    out = (y * w).to(tl.bfloat16)
    tl.store(OUT + base + cols, out)


@triton.jit
def _tile_kernel(X, R, W, H, OUT, M, stride, N, eps,
                 ROWS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    rmask = rows < M

    offs = rows[:, None] * stride + cols[None, :]
    mask = rmask[:, None]

    w = tl.load(W + cols)
    x = tl.load(X + offs, mask=mask, other=0.0, eviction_policy="evict_first")
    r = tl.load(R + offs, mask=mask, other=0.0, eviction_policy="evict_first")
    h = (x + r).to(tl.bfloat16)
    tl.store(H + offs, h, mask=mask)

    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=1) * (1.0 / N)
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (hf * rstd[:, None]).to(tl.bfloat16)
    out = (y * w[None, :]).to(tl.bfloat16)
    tl.store(OUT + offs, out, mask=mask)


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    n_rows, n_cols = x.shape
    if not x.is_contiguous():
        x = x.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    h = torch.empty_like(x)
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(n_cols)
    stride = x.stride(0)

    if n_rows <= 64:
        # Decode: latency-bound. One row per program; enough programs is
        # impossible at tiny M, so minimize per-program work and launch cost.
        _row_kernel[(n_rows,)](
            x, residual, weight, h, out, stride, n_cols, eps,
            BLOCK=BLOCK, num_warps=4,
        )
        return h, out

    # Prefill: bandwidth-bound. Process ROWS rows per program so the weight
    # vector is amortized and loads are issued as dense 2D tiles; num_warps
    # is matched to ROWS so each warp owns a full row's reduction (warp-local,
    # no cross-warp traffic), and streamed inputs use evict_first to preserve
    # L2 for other programs' data.
    ROWS = 8
    n_prog = triton.cdiv(n_rows, ROWS)
    _tile_kernel[(n_prog,)](
        x, residual, weight, h, out, n_rows, stride, n_cols, eps,
        ROWS=ROWS, BLOCK=BLOCK, num_warps=8,
    )
    return h, out
