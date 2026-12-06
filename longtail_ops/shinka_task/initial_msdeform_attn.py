# EVOLVE-BLOCK-START
# IDEA: straightforward fused Triton port: one program = BR (query, head) rows x D channels; bilinear weights are
#       computed once per row (not per channel), the 4 taps of every level/point are gathered as D-wide vectors.
import functools

import torch
import triton
import triton.language as tl


@functools.lru_cache(maxsize=64)
def _level_table(spatial_shapes, device):
    # (L, 3) int32: height, width, start offset of the level inside value's S axis. Constant metadata, cached.
    rows, start = [], 0
    for h, w in spatial_shapes:
        rows.append((int(h), int(w), start))
        start += int(h) * int(w)
    return torch.tensor(rows, dtype=torch.int32, device=device)


@triton.jit
def _msda_kernel(value_ptr, loc_ptr, aw_ptr, out_ptr, table_ptr, n_rows, S, Lq,
                 H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, L: tl.constexpr, P: tl.constexpr,
                 BR: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BR + tl.arange(0, BR)            # row = (n * Lq + q) * H + h
    rmask = r < n_rows
    head = r % H
    n = (r // H) // Lq
    d = tl.arange(0, DP)
    dmask = d < D
    acc = tl.zeros([BR, DP], dtype=tl.float32)
    for l in tl.static_range(L):
        hh = tl.load(table_ptr + 3 * l)
        ww = tl.load(table_ptr + 3 * l + 1)
        start = tl.load(table_ptr + 3 * l + 2)
        hf = hh.to(tl.float32)
        wf = ww.to(tl.float32)
        for p in tl.static_range(P):
            off = r * (L * P) + (l * P + p)
            x = tl.load(loc_ptr + off * 2, mask=rmask, other=0.0) * wf - 0.5
            y = tl.load(loc_ptr + off * 2 + 1, mask=rmask, other=0.0) * hf - 0.5
            a = tl.load(aw_ptr + off, mask=rmask, other=0.0)
            # far-away samples contribute zero anyway; clamping keeps the int conversion safe
            x = tl.minimum(tl.maximum(x, -2.0), wf + 1.0)
            y = tl.minimum(tl.maximum(y, -2.0), hf + 1.0)
            x0f = tl.floor(x)
            y0f = tl.floor(y)
            lx = x - x0f
            ly = y - y0f
            x0 = x0f.to(tl.int32)
            y0 = y0f.to(tl.int32)
            x1 = x0 + 1
            y1 = y0 + 1
            vx0 = (x0 >= 0) & (x0 < ww)
            vx1 = (x1 >= 0) & (x1 < ww)
            vy0 = (y0 >= 0) & (y0 < hh)
            vy1 = (y1 >= 0) & (y1 < hh)
            base = n * S + start

            idx = ((base + y0 * ww + x0) * H + head) * D
            v = tl.load(value_ptr + idx[:, None] + d[None, :], mask=(rmask & vx0 & vy0)[:, None] & dmask[None, :], other=0.0)
            acc += (a * (1.0 - lx) * (1.0 - ly))[:, None] * v

            idx = ((base + y0 * ww + x1) * H + head) * D
            v = tl.load(value_ptr + idx[:, None] + d[None, :], mask=(rmask & vx1 & vy0)[:, None] & dmask[None, :], other=0.0)
            acc += (a * lx * (1.0 - ly))[:, None] * v

            idx = ((base + y1 * ww + x0) * H + head) * D
            v = tl.load(value_ptr + idx[:, None] + d[None, :], mask=(rmask & vx0 & vy1)[:, None] & dmask[None, :], other=0.0)
            acc += (a * (1.0 - lx) * ly)[:, None] * v

            idx = ((base + y1 * ww + x1) * H + head) * D
            v = tl.load(value_ptr + idx[:, None] + d[None, :], mask=(rmask & vx1 & vy1)[:, None] & dmask[None, :], other=0.0)
            acc += (a * lx * ly)[:, None] * v
    tl.store(out_ptr + (r * D)[:, None] + d[None, :], acc, mask=rmask[:, None] & dmask[None, :])


def forward(value, spatial_shapes, sampling_locations, attention_weights):
    N, S, H, D = value.shape
    _, Lq, _, L, P, _ = sampling_locations.shape
    table = _level_table(tuple(spatial_shapes), value.device)
    out = torch.empty((N, Lq, H * D), device=value.device, dtype=value.dtype)
    n_rows = N * Lq * H
    BR = 4
    _msda_kernel[(triton.cdiv(n_rows, BR),)](
        value, sampling_locations, attention_weights, out, table, n_rows, S, Lq,
        H=H, D=D, DP=triton.next_power_of_2(D), L=L, P=P, BR=BR, num_warps=4,
    )
    return out
# EVOLVE-BLOCK-END
