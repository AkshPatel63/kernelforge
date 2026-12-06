import torch
import triton
import triton.language as tl


@triton.jit
def _fused_row(
    X, R, W, H, OUT,
    stride, N, eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    base = row * stride
    w = tl.load(W + cols, mask=mask, other=0.0)
    x = tl.load(X + base + cols, mask=mask, other=0.0)
    r = tl.load(R + base + cols, mask=mask, other=0.0)
    h = (x.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
    tl.store(H + base + cols, h, mask=mask)
    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=0) * (1.0 / N)
    rstd = tl.rsqrt(var + eps)
    y = (hf * rstd).to(tl.bfloat16)
    out = (y.to(tl.float32) * w.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + base + cols, out, mask=mask)


@triton.jit
def _fused_multi(
    X, R, W, H, OUT,
    stride, N, M, eps,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < M
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    w = tl.load(W + cols, mask=mask, other=0.0)
    offs = rows[:, None] * stride + cols[None, :]
    cmask = rmask[:, None] & mask[None, :]
    x = tl.load(X + offs, mask=cmask, other=0.0)
    r = tl.load(R + offs, mask=cmask, other=0.0)
    h = (x.to(tl.float32) + r.to(tl.float32)).to(tl.bfloat16)
    tl.store(H + offs, h, mask=cmask)
    hf = h.to(tl.float32)
    var = tl.sum(hf * hf, axis=1) * (1.0 / N)
    rstd = tl.rsqrt(var + eps)
    y = (hf * rstd[:, None]).to(tl.bfloat16)
    out = (y.to(tl.float32) * w[None, :].to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + offs, out, mask=cmask)


def fused_add_rmsnorm(x, residual, weight, eps=1e-6):
    M, N = x.shape
    h = torch.empty_like(x)
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(N)
    stride = x.stride(0)

    if M <= 32:
        # decode: launch-latency bound. one program per row, few warps.
        nw = 2 if BLOCK <= 1024 else 4
        _fused_row[(M,)](
            x, residual, weight, h, out, stride, N, eps,
            BLOCK=BLOCK, num_warps=nw,
        )
    else:
        # prefill: bandwidth bound. pick ROWS so CTA count >> SM count,
        # and use 4 warps for wide per-thread work.
        if M >= 2048:
            ROWS = 4
        elif M >= 256:
            ROWS = 2
        else:
            ROWS = 1
        grid = (triton.cdiv(M, ROWS),)
        _fused_multi[grid](
            x, residual, weight, h, out, stride, N, M, eps,
            BLOCK=BLOCK, ROWS=ROWS, num_warps=4,
        )
    return h, out
