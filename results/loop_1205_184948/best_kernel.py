import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Mask-free fast path: N is a power of two (1024 here), M is a multiple of
# BLOCK_M, and we choose num_warps == BLOCK_M so each row gets one warp.
# ---------------------------------------------------------------------------
@triton.jit
def _add_rmsnorm_full(X, R, W, H, OUT, eps,
                      N: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, N)
    offs = rows[:, None] * N + cols[None, :]

    # Streaming inputs; W is tiny and stays in L2.
    x = tl.load(X + offs, eviction_policy="evict_first").to(tl.float32)
    r = tl.load(R + offs, eviction_policy="evict_first").to(tl.float32)

    # bf16 residual add, matching PyTorch's rounding.
    h = (x + r).to(tl.bfloat16)
    tl.store(H + offs, h, eviction_policy="evict_first")

    # fp32 statistics.
    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=1) * (1.0 / N)
    rstd = 1.0 / tl.sqrt(var + eps)

    # bf16 round before multiplying by weight, as in the reference.
    y = (hf * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    tl.store(OUT + offs, (y * w[None, :]).to(tl.bfloat16),
             eviction_policy="evict_first")


# ---------------------------------------------------------------------------
# Generic fallback for non-power-of-two N.
# ---------------------------------------------------------------------------
@triton.jit
def _add_rmsnorm_masked(X, R, W, H, OUT, M, eps,
                        N: tl.constexpr, BLOCK_N: tl.constexpr,
                        BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < M) & (cols[None, :] < N)
    offs = rows[:, None] * N + cols[None, :]

    x = tl.load(X + offs, mask=m, other=0.0,
                eviction_policy="evict_first").to(tl.float32)
    r = tl.load(R + offs, mask=m, other=0.0,
                eviction_policy="evict_first").to(tl.float32)

    h = (x + r).to(tl.bfloat16)
    tl.store(H + offs, h, mask=m, eviction_policy="evict_first")

    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=1) * (1.0 / N)
    rstd = 1.0 / tl.sqrt(var + eps)

    y = (hf * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
    w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    tl.store(OUT + offs, (y * w[None, :]).to(tl.bfloat16),
             mask=m, eviction_policy="evict_first")


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    M, N = x.shape

    # One allocation for both outputs -> cheap host path, especially at M=16.
    buf = torch.empty((2, M, N), dtype=x.dtype, device=x.device)
    h = buf[0]
    out = buf[1]

    # num_warps == BLOCK_M gives one warp per row for the power-of-two N path.
    if M >= 2048:
        bm, nw = 8, 8
    elif M >= 512:
        bm, nw = 4, 4
    else:
        bm, nw = 1, 4

    if M % bm:
        bm, nw = 1, 4  # keep the mask-free path valid for arbitrary M

    grid = (M // bm,)

    if (N & (N - 1)) == 0:
        _add_rmsnorm_full[grid](
            x, residual, weight, h, out, eps,
            N=N, BLOCK_M=bm, num_warps=nw, num_stages=1,
        )
    else:
        bn = 1 << (N - 1).bit_length()
        _add_rmsnorm_masked[grid](
            x, residual, weight, h, out, M, eps,
            N=N, BLOCK_N=bn, BLOCK_M=bm, num_warps=nw, num_stages=1,
        )

    return h, out
