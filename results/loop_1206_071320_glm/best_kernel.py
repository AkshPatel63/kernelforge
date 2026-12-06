# Fused residual-add + RMSNorm (Qwen3 decoder block), bf16 in/out, fp32 stats.
# One program handles a contiguous tile of ROWS x 1024 elements (rows are
# contiguous, so the tile is one flat memory span -> wide vectorized accesses).
# Small M uses ROWS=1 (same shape as baseline); large M uses ROWS=4 for MLP.
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rmsnorm_kernel(X, RES, W, H, OUT, M, N, eps,
                              ROWS: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_N)
    rmask = rows < M
    cmask = cols < N
    mask = rmask[:, None] & cmask[None, :]
    offs = rows[:, None] * N + cols[None, :]

    x = tl.load(X + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    r = tl.load(RES + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    h = (x + r).to(tl.bfloat16)                     # bf16-rounded residual add
    tl.store(H + offs, h, mask=mask, cache_modifier=".cs")

    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=1) / N                # fp32 mean of squares per row
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (hf * rstd[:, None]).to(tl.bfloat16).to(tl.float32)  # match HF bf16 cast
    w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
    tl.store(OUT + offs, (y * w[None, :]).to(tl.bfloat16),
             mask=mask, cache_modifier=".cs")


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    M, N = x.shape
    h = torch.empty_like(x)
    out = torch.empty_like(x)

    if M >= 512:
        rows, warps = 4, 8      # prefill: multi-row tiles, high MLP
    elif M >= 64:
        rows, warps = 2, 4
    else:
        rows, warps = 1, 4      # decode: keep per-row parallelism (grid = M)

    grid = (triton.cdiv(M, rows),)
    _fused_add_rmsnorm_kernel[grid](
        x, residual, weight, h, out, M, N, eps,
        ROWS=rows, BLOCK_N=triton.next_power_of_2(N), num_warps=warps,
    )
    return h, out
