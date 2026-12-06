# EVOLVE-BLOCK-START
# IDEA: reuse in this gather-bound op is decided by how compact a program's query set is in value space, so a
#       cached shape-only permutation reorders the queries into 4x8 spatial tiles (each level's own query range is
#       tiled with that level's width) before the block loop runs: a program then touches a ~10x14 pixel patch
#       instead of a 38x6 stripe, cutting the value lines it must re-fetch per (query, head) by ~1.6x. The common
#       P=4 / L<=4 path bakes the level geometry in as constexprs (no table traffic, no runtime division) and
#       fetches the sampling plan ONE LEVEL at a time (32 coordinate + 16 weight bytes per query) so only 12 plan
#       vectors are live. Value taps are clamped (never masked), stay full unmasked vector loads, carry
#       evict_last, out-of-range taps are killed by a zero weight, and every tap base is asserted D-aligned.
#       Each point's four independent bilinear gathers are issued back-to-back before the accumulator
#       chain (BATCHED) so their L1/L2 latencies overlap instead of serialising load -> fma -> load.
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


@functools.lru_cache(maxsize=1)
def _num_sms():
    try:
        return int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    except Exception:
        return 132


@functools.lru_cache(maxsize=64)
def _perm_table(spatial_shapes, th, tw, device):
    # Constant, shape-only metadata: query ids reordered so that each block of th*tw consecutive slots is a
    # compact 2-D tile of the query's OWN level (encoder queries sit at their own pixel, and the level's query
    # range is row-major in that level's width). -1 marks padding slots.
    idx = []
    start = 0
    for h, w in spatial_shapes:
        for ty in range(-(-h // th)):
            for tx in range(-(-w // tw)):
                for dy in range(th):
                    y = ty * th + dy
                    if y >= h:
                        break
                    row = start + y * w + tx * tw
                    for dx in range(tw):
                        if tx * tw + dx < w:
                            idx.append(row + dx)
        start += h * w
    idx.extend([-1] * ((-len(idx)) % (th * tw)))
    return torch.tensor(idx, dtype=torch.int32, device=device)


@triton.jit
def _tap(value_ptr, idx, d, dmask, DEQ: tl.constexpr):
    off = idx[:, None] + d[None, :]
    # evict_last: these value lines are re-read by every point/level of this program and by the neighbouring
    # tile blocks, so they must be the ones that survive in L1/L2 while the streamed loc/aw plan passes by.
    if DEQ:
        return tl.load(value_ptr + off, eviction_policy="evict_last")
    else:
        return tl.load(value_ptr + off, mask=dmask, other=0.0,
                       eviction_policy="evict_last")


@triton.jit
def _split4(v, BQ: tl.constexpr):
    # [BQ, 4] -> four [BQ] scalars, in element order
    e, o = tl.split(tl.reshape(v, (BQ, 2, 2)))
    v0, v2 = tl.split(e)
    v1, v3 = tl.split(o)
    return v0, v1, v2, v3


@triton.jit
def _point4(acc, value_ptr, x, y, a, d, dmask, base, hh, ww, hf, wf, wstride,
            H: tl.constexpr, D: tl.constexpr, DEQ: tl.constexpr,
            BATCHED: tl.constexpr):
    HD: tl.constexpr = H * D
    x = x * wf - 0.5
    y = y * hf - 0.5

    # Samples farther outside than this have four zero taps. Clamping also keeps
    # the subsequent float-to-int conversions and clamped addresses safe.
    x = tl.minimum(tl.maximum(x, -2.0), wf + 1.0)
    y = tl.minimum(tl.maximum(y, -2.0), hf + 1.0)
    x0f = tl.floor(x)
    y0f = tl.floor(y)
    lx = x - x0f
    ly = y - y0f
    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)

    xa = tl.minimum(tl.maximum(x0, 0), ww - 1)
    xb = tl.minimum(tl.maximum(x0 + 1, 0), ww - 1)
    ya = tl.minimum(tl.maximum(y0, 0), hh - 1)
    yb = tl.minimum(tl.maximum(y0 + 1, 0), hh - 1)

    wy0 = tl.where((y0 >= 0) & (y0 < hh), 1.0 - ly, 0.0)
    wy1 = tl.where((y0 + 1 >= 0) & (y0 + 1 < hh), ly, 0.0)
    ax0 = tl.where((x0 >= 0) & (x0 < ww), a * (1.0 - lx), 0.0)
    ax1 = tl.where((x0 + 1 >= 0) & (x0 + 1 < ww), a * lx, 0.0)

    axo = xa * HD
    bxo = xb * HD
    ayo = base + ya * wstride
    byo = base + yb * wstride
    # every tap base is a multiple of D (HD, the head offset and wstride all are), so assert the channel
    # vector is 16B-aligned and let the compiler emit full-width vector gathers.
    i00 = tl.multiple_of(ayo + axo, D)
    i01 = tl.multiple_of(ayo + bxo, D)
    i10 = tl.multiple_of(byo + axo, D)
    i11 = tl.multiple_of(byo + bxo, D)

    if BATCHED:
        # issue all four independent gathers before the accumulator chain so their L1/L2
        # latencies overlap instead of serialising load -> fma -> load
        w00 = (ax0 * wy0)[:, None]
        w01 = (ax1 * wy0)[:, None]
        w10 = (ax0 * wy1)[:, None]
        w11 = (ax1 * wy1)[:, None]
        v00 = _tap(value_ptr, i00, d, dmask, DEQ)
        v01 = _tap(value_ptr, i01, d, dmask, DEQ)
        v10 = _tap(value_ptr, i10, d, dmask, DEQ)
        v11 = _tap(value_ptr, i11, d, dmask, DEQ)
        acc += w00 * v00
        acc += w01 * v01
        acc += w10 * v10
        acc += w11 * v11
    else:
        v = _tap(value_ptr, i00, d, dmask, DEQ)
        acc += (ax0 * wy0)[:, None] * v
        v = _tap(value_ptr, i01, d, dmask, DEQ)
        acc += (ax1 * wy0)[:, None] * v
        v = _tap(value_ptr, i10, d, dmask, DEQ)
        acc += (ax0 * wy1)[:, None] * v
        v = _tap(value_ptr, i11, d, dmask, DEQ)
        acc += (ax1 * wy1)[:, None] * v
    return acc


@triton.jit
def _msda_plan_kernel(value_ptr, loc_ptr, aw_ptr, out_ptr, perm_ptr, Lq, n_qblocks, S,
                      h0: tl.constexpr, w0: tl.constexpr, s0: tl.constexpr,
                      h1: tl.constexpr, w1: tl.constexpr, s1: tl.constexpr,
                      h2: tl.constexpr, w2: tl.constexpr, s2: tl.constexpr,
                      h3: tl.constexpr, w3: tl.constexpr, s3: tl.constexpr,
                      H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
                      L: tl.constexpr, BQ: tl.constexpr, DEQ: tl.constexpr,
                      GRID2D: tl.constexpr, PERM: tl.constexpr,
                      BATCHED: tl.constexpr):
    HD: tl.constexpr = H * D
    if GRID2D:
        qb = tl.program_id(0)
        t = tl.program_id(1)
    else:
        pid = tl.program_id(0)
        qb = pid % n_qblocks
        t = pid // n_qblocks
    h = t % H
    n = t // H

    slot = qb * BQ + tl.arange(0, BQ)
    if PERM:
        # slots hold pre-tiled query ids (constant shape-only metadata, -1 = padding): one block is a
        # compact th x tw spatial patch of the query's own level, so neighbouring queries share lines.
        qt = tl.load(perm_ptr + slot)
        ok = qt >= 0
        q = tl.where(ok, qt, 0)
    else:
        q = slot
        ok = q < Lq
        q = tl.where(ok, q, 0)
    rq = n * Lq + q
    d = tl.arange(0, DP)
    dmask = (d < D)[None, :]
    row = (rq * H + h) * (L * 4)
    hd = h * D
    acc = tl.zeros([BQ, DP], dtype=tl.float32)

    for l in tl.static_range(L):
        if l == 0:
            hh, ww, start = h0, w0, s0
        elif l == 1:
            hh, ww, start = h1, w1, s1
        elif l == 2:
            hh, ww, start = h2, w2, s2
        else:
            hh, ww, start = h3, w3, s3
        hf = hh * 1.0
        wf = ww * 1.0
        wstride = ww * HD
        base = (n * S + start) * HD + hd

        # Only the four points of THIS level are live: 32 contiguous coordinate bytes and 16 weight bytes
        # per query, each fetched as one vector load and consumed inside the static point loop. Keeping
        # the whole L*4-point plan live would cost 3*L*4 registers/thread and halve occupancy.
        off = row[:, None] + (l * 4 + tl.arange(0, 4))[None, :]
        xy = tl.load(loc_ptr + (off * 2)[:, :, None] + tl.arange(0, 2)[None, None, :],
                     eviction_policy="evict_first")
        x, y = tl.split(xy)
        a = tl.load(aw_ptr + off, eviction_policy="evict_first")
        x0, x1, x2, x3 = _split4(x, BQ)
        y0, y1, y2, y3 = _split4(y, BQ)
        a0, a1, a2, a3 = _split4(a, BQ)

        for p in tl.static_range(4):
            if p == 0:
                xv, yv, av = x0, y0, a0
            elif p == 1:
                xv, yv, av = x1, y1, a1
            elif p == 2:
                xv, yv, av = x2, y2, a2
            else:
                xv, yv, av = x3, y3, a3
            acc = _point4(acc, value_ptr, xv, yv, av, d, dmask,
                          base, hh, ww, hf, wf, wstride, H, D, DEQ, BATCHED)

    ooff = tl.multiple_of((rq * H + h) * D, D)
    # write-once output: evict first so the value lines keep the cache capacity
    tl.store(out_ptr + ooff[:, None] + d[None, :], acc,
             mask=ok[:, None] & dmask, eviction_policy="evict_first")


@triton.jit
def _msda_generic_kernel(value_ptr, loc_ptr, aw_ptr, out_ptr, table_ptr,
                         Lq, n_qblocks, S,
                         H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
                         L: tl.constexpr, P: tl.constexpr, BQ: tl.constexpr,
                         DEQ: tl.constexpr, GRID2D: tl.constexpr,
                         BATCHED: tl.constexpr):
    HD: tl.constexpr = H * D
    if GRID2D:
        qb = tl.program_id(0)
        t = tl.program_id(1)
    else:
        pid = tl.program_id(0)
        qb = pid % n_qblocks
        t = pid // n_qblocks
    h = t % H
    n = t // H

    q = qb * BQ + tl.arange(0, BQ)
    qc = tl.minimum(q, Lq - 1)
    d = tl.arange(0, DP)
    dmask = (d < D)[None, :]
    row = ((n * Lq + qc) * H + h) * (L * P)
    acc = tl.zeros([BQ, DP], dtype=tl.float32)

    for l in tl.static_range(L):
        hh = tl.load(table_ptr + 3 * l)
        ww = tl.load(table_ptr + 3 * l + 1)
        start = tl.load(table_ptr + 3 * l + 2)
        hf = hh.to(tl.float32)
        wf = ww.to(tl.float32)
        wstride = ww * HD
        base = (n * S + start) * HD + h * D
        for p in tl.static_range(P):
            off = row + (l * P + p)
            x = tl.load(loc_ptr + off * 2)
            y = tl.load(loc_ptr + off * 2 + 1)
            a = tl.load(aw_ptr + off)
            acc = _point4(acc, value_ptr, x, y, a, d, dmask,
                          base, hh, ww, hf, wf, wstride, H, D, DEQ, BATCHED)

    ooff = tl.multiple_of(((n * Lq + qc) * H + h) * D, D)
    tl.store(out_ptr + ooff[:, None] + d[None, :], acc,
             mask=(q < Lq)[:, None] & dmask)


def forward(value, spatial_shapes, sampling_locations, attention_weights):
    N, S, H, D = value.shape
    _, Lq, _, L, P, _ = sampling_locations.shape
    if Lq == 0:                                   # degenerate: no work at all, skip table/alloc/launch
        return value.new_empty((N, 0, H * D))
    shapes = tuple((int(h), int(w)) for h, w in spatial_shapes)
    out = torch.empty((N, Lq, H * D), device=value.device, dtype=value.dtype)
    DP = triton.next_power_of_2(D)
    DEQ = (DP == D)

    # 32 adjacent queries per program (still 4 floats = one 16B vector per thread) roughly doubles the
    # cross-query line reuse of the coarse levels; shrink only when the grid would no longer fill the GPU.
    nprog = _num_sms() * 4
    BQ = 32
    while BQ > 1 and N * H * triton.cdiv(Lq, BQ) < nprog:
        BQ //= 2
    n_qblocks = triton.cdiv(Lq, BQ)
    num_warps = max(1, min(8, (BQ * DP) // 128))    # ~4 elements (one 16B vector) per thread
    # query-fastest 2D grid: adjacent CTAs own adjacent queries, and no runtime integer div/mod is needed
    grid2d = N * H <= 65535
    grid = (n_qblocks, N * H) if grid2d else (N * H * n_qblocks,)

    if P == 4 and L <= 4:
        # the three benchmark families (Grounding DINO enc/dec L=4, Mask2Former pixel decoder L=3) all hit
        # this path: level geometry becomes constexpr, so no per-level table loads and no runtime divides.
        rows = []
        start = 0
        for hh, ww in shapes:
            rows.append((hh, ww, start))
            start += hh * ww
        while len(rows) < 4:
            rows.append((1, 1, 0))
        (h0, w0, s0), (h1, w1, s1), (h2, w2, s2), (h3, w3, s3) = rows
        # Lq == S means every query sits at its own pixel, so a spatial tiling of the query ids turns each
        # block into a compact patch of the level; otherwise (decoder) the permutation buys nothing.
        use_perm = (Lq == S) and BQ >= 8
        if use_perm:
            tw = 8
            th = max(1, BQ // tw)
            perm = _perm_table(shapes, th, tw, value.device)
        else:
            perm = out                       # unused dummy pointer, never dereferenced when PERM=False
        _msda_plan_kernel[grid](
            value, sampling_locations, attention_weights, out, perm,
            Lq, n_qblocks, S,
            h0=h0, w0=w0, s0=s0, h1=h1, w1=w1, s1=s1,
            h2=h2, w2=w2, s2=s2, h3=h3, w3=w3, s3=s3,
            H=H, D=D, DP=DP, L=L, BQ=BQ, DEQ=DEQ, GRID2D=grid2d, PERM=use_perm,
            BATCHED=True,
            num_warps=num_warps,
        )
    else:
        table = _level_table(shapes, value.device)
        _msda_generic_kernel[grid](
            value, sampling_locations, attention_weights, out, table,
            Lq, n_qblocks, S,
            H=H, D=D, DP=DP, L=L, P=P, BQ=BQ, DEQ=DEQ, GRID2D=grid2d,
            BATCHED=True,
            num_warps=num_warps,
        )
    return out
# EVOLVE-BLOCK-END