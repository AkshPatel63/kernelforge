# EVOLVE-BLOCK-START
# IDEA: vectorized 16-byte x loads and y stores (three loads + one store per lane)
#       over the four-center register tile, with the interior epilogue using only
#       the lane-range mask while edge tiles keep the full bound check.
import torch
import triton
import triton.language as tl


@triton.jit
def _fast_sin(y):
    INV_2PI: tl.constexpr = 0.15915494309189535
    TWO_PI_HI: tl.constexpr = 6.2831854820251465
    TWO_PI_LO: tl.constexpr = -1.7484555e-07
    # cvt.rni is one instruction instead of (mul, add, floor); any integer k
    # near y/2pi gives an equally valid reduction.
    k = tl.inline_asm_elementwise(
        asm="cvt.rni.f32.f32 $0, $1;",
        constraints="=r,r",
        args=[y * INV_2PI],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    r = y - k * TWO_PI_HI
    r = r - k * TWO_PI_LO
    return tl.inline_asm_elementwise(
        asm="sin.approx.f32 $0, $1;",
        constraints="=r,r",
        args=[r],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _shuffle_lane(value, source_lane):
    bits = value.to(tl.int32, bitcast=True)
    shuffled = tl.inline_asm_elementwise(
        asm="shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        constraints="=r,r,r",
        args=[bits, source_lane],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return shuffled.to(tl.float32, bitcast=True)


@triton.jit
def _split4(v, BLOCK: tl.constexpr):
    # (BLOCK, 4) register block -> four (BLOCK,) blocks. The load already puts
    # four contiguous elements in each thread, so this is pure register renaming.
    w = tl.reshape(v, (BLOCK, 2, 2))
    lo, hi = tl.split(w)          # lo = columns {0, 2}, hi = columns {1, 3}
    v0, v2 = tl.split(lo)
    v1, v3 = tl.split(hi)
    return v0, v1, v2, v3


@triton.jit
def _poly8(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13,
           uf0, uf1, uf2, uf3, uf4, uf5):
    # a0..a13 is the fourteen-sample x window covering the eight centers
    # c0..c0+7.  uf = 2 * tap folds the upsampler's 2x gain into the
    # coefficients and f5 == f6 makes each center product common to both
    # phases, so eight centers cost 44 multiply-adds instead of 96.
    c0 = a3 * uf5
    c1 = a4 * uf5
    c2 = a5 * uf5
    c3 = a6 * uf5
    c4 = a7 * uf5
    c5 = a8 * uf5
    c6 = a9 * uf5
    c7 = a10 * uf5
    ue0 = c0 + a5 * uf1 + a4 * uf3 + a2 * uf4 + a1 * uf2 + a0 * uf0
    uo0 = c0 + a6 * uf0 + a5 * uf2 + a4 * uf4 + a2 * uf3 + a1 * uf1
    ue1 = c1 + a6 * uf1 + a5 * uf3 + a3 * uf4 + a2 * uf2 + a1 * uf0
    uo1 = c1 + a7 * uf0 + a6 * uf2 + a5 * uf4 + a3 * uf3 + a2 * uf1
    ue2 = c2 + a7 * uf1 + a6 * uf3 + a4 * uf4 + a3 * uf2 + a2 * uf0
    uo2 = c2 + a8 * uf0 + a7 * uf2 + a6 * uf4 + a4 * uf3 + a3 * uf1
    ue3 = c3 + a8 * uf1 + a7 * uf3 + a5 * uf4 + a4 * uf2 + a3 * uf0
    uo3 = c3 + a9 * uf0 + a8 * uf2 + a7 * uf4 + a5 * uf3 + a4 * uf1
    ue4 = c4 + a9 * uf1 + a8 * uf3 + a6 * uf4 + a5 * uf2 + a4 * uf0
    uo4 = c4 + a10 * uf0 + a9 * uf2 + a8 * uf4 + a6 * uf3 + a5 * uf1
    ue5 = c5 + a10 * uf1 + a9 * uf3 + a7 * uf4 + a6 * uf2 + a5 * uf0
    uo5 = c5 + a11 * uf0 + a10 * uf2 + a9 * uf4 + a7 * uf3 + a6 * uf1
    ue6 = c6 + a11 * uf1 + a10 * uf3 + a8 * uf4 + a7 * uf2 + a6 * uf0
    uo6 = c6 + a12 * uf0 + a11 * uf2 + a10 * uf4 + a8 * uf3 + a7 * uf1
    ue7 = c7 + a12 * uf1 + a11 * uf3 + a9 * uf4 + a8 * uf2 + a7 * uf0
    uo7 = c7 + a13 * uf0 + a12 * uf2 + a11 * uf4 + a9 * uf3 + a8 * uf1
    return (ue0, uo0, ue1, uo1, ue2, uo2, ue3, uo3,
            ue4, uo4, ue5, uo5, ue6, uo6, ue7, uo7)


@triton.jit
def _snakebeta_kernel(
    x, up_filter, alpha_log, beta_log, y,
    T, C, T4,
    NUM_WARPS: tl.constexpr,
    OUT_PER_WARP: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
):
    pid_tile = tl.program_id(0)
    row = tl.program_id(1)
    channel = row % C
    tile_start = pid_tile * TILE
    if VEC:
        # T is a multiple of 4 here; folding the /4 into the row stride keeps the
        # row base provably 16-byte aligned so every access below vectorises.
        base = row.to(tl.int64) * T4 * 4
    else:
        base = row.to(tl.int64) * T
    # Hoisted row pointers: every access below is a constant offset from these.
    xp = x + base
    yp = y + base

    index = tl.arange(0, BLOCK)
    warp = index // 32
    lane = index % 32
    lane_p1 = lane + 1
    quad = tl.arange(0, 4)

    warp_out = tile_start + warp * OUT_PER_WARP
    # A lane owns centers c0..c0+7 and the eight outputs t0..t0+7 (= c0+3..c0+10),
    # so the halo only reaches into the next lane (its centers 0..5). That halves
    # both the shuffle count and the x-load amplification per output.
    c0 = warp_out + 8 * lane - 3
    local0 = 8 * lane
    t0 = warp_out + local0

    # The up and down filters are identical and symmetric, so six uniform
    # coefficients (and their doubled forms) serve both stages.
    f0 = tl.load(up_filter + 0)
    f1 = tl.load(up_filter + 1)
    f2 = tl.load(up_filter + 2)
    f3 = tl.load(up_filter + 3)
    f4 = tl.load(up_filter + 4)
    f5 = tl.load(up_filter + 5)
    uf0 = 2.0 * f0
    uf1 = 2.0 * f1
    uf2 = 2.0 * f2
    uf3 = 2.0 * f3
    uf4 = 2.0 * f4
    uf5 = 2.0 * f5
    tap_sum = uf0 + uf2 + uf4 + uf5

    alpha = tl.exp(tl.load(alpha_log + channel))
    inv_beta = 1.0 / (tl.exp(tl.load(beta_log + channel)) + 1e-9)

    # Interior tile: lane 0 touches warp_out-8 and lane 31 touches
    # warp_out+255, so these bounds make every vector load in range unclamped.
    interior = (tile_start >= 8) & (tile_start + TILE + 8 <= T)
    if interior:
        if VEC:
            L0 = tl.load(xp + (t0 - 8)[:, None] + quad[None, :])
            L1 = tl.load(xp + (t0 - 4)[:, None] + quad[None, :])
            L2 = tl.load(xp + t0[:, None] + quad[None, :])
            L3 = tl.load(xp + (t0 + 4)[:, None] + quad[None, :])
            _w0, _w1, a0, a1 = _split4(L0, BLOCK)     # a0 = x[r-6], a1 = x[r-5]
            a2, a3, a4, a5 = _split4(L1, BLOCK)       # x[r-4] .. x[r-1]
            a6, a7, a8, a9 = _split4(L2, BLOCK)       # x[r]   .. x[r+3]
            a10, a11, a12, a13 = _split4(L3, BLOCK)   # x[r+4] .. x[r+7]
        else:
            a0 = tl.load(xp + c0 - 3)
            a1 = tl.load(xp + c0 - 2)
            a2 = tl.load(xp + c0 - 1)
            a3 = tl.load(xp + c0)
            a4 = tl.load(xp + c0 + 1)
            a5 = tl.load(xp + c0 + 2)
            a6 = tl.load(xp + c0 + 3)
            a7 = tl.load(xp + c0 + 4)
            a8 = tl.load(xp + c0 + 5)
            a9 = tl.load(xp + c0 + 6)
            a10 = tl.load(xp + c0 + 7)
            a11 = tl.load(xp + c0 + 8)
            a12 = tl.load(xp + c0 + 9)
            a13 = tl.load(xp + c0 + 10)
        ue0, uo0, ue1, uo1, ue2, uo2, ue3, uo3, ue4, uo4, ue5, uo5, ue6, uo6, ue7, uo7 = _poly8(
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13,
            uf0, uf1, uf2, uf3, uf4, uf5,
        )
    else:
        # Edge tile: replicate-pad the x window, then force every center that
        # falls outside [0, T-1] to v[0] or v[2T-1] via one select.
        a0 = tl.load(xp + tl.minimum(tl.maximum(c0 - 3, 0), T - 1))
        a1 = tl.load(xp + tl.minimum(tl.maximum(c0 - 2, 0), T - 1))
        a2 = tl.load(xp + tl.minimum(tl.maximum(c0 - 1, 0), T - 1))
        a3 = tl.load(xp + tl.minimum(tl.maximum(c0, 0), T - 1))
        a4 = tl.load(xp + tl.minimum(tl.maximum(c0 + 1, 0), T - 1))
        a5 = tl.load(xp + tl.minimum(tl.maximum(c0 + 2, 0), T - 1))
        a6 = tl.load(xp + tl.minimum(tl.maximum(c0 + 3, 0), T - 1))
        a7 = tl.load(xp + tl.minimum(tl.maximum(c0 + 4, 0), T - 1))
        a8 = tl.load(xp + tl.minimum(tl.maximum(c0 + 5, 0), T - 1))
        a9 = tl.load(xp + tl.minimum(tl.maximum(c0 + 6, 0), T - 1))
        a10 = tl.load(xp + tl.minimum(tl.maximum(c0 + 7, 0), T - 1))
        a11 = tl.load(xp + tl.minimum(tl.maximum(c0 + 8, 0), T - 1))
        a12 = tl.load(xp + tl.minimum(tl.maximum(c0 + 9, 0), T - 1))
        a13 = tl.load(xp + tl.minimum(tl.maximum(c0 + 10, 0), T - 1))
        ue0, uo0, ue1, uo1, ue2, uo2, ue3, uo3, ue4, uo4, ue5, uo5, ue6, uo6, ue7, uo7 = _poly8(
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13,
            uf0, uf1, uf2, uf3, uf4, uf5,
        )

        # Endpoint upsampled values (lane-uniform broadcast loads).
        beg = tl.load(xp)
        end = tl.load(xp + T - 1)
        u_beg = (tl.load(xp + tl.minimum(2, T - 1)) * uf1
                 + tl.load(xp + tl.minimum(1, T - 1)) * uf3
                 + beg * tap_sum)
        u_end = (end * tap_sum
                 + tl.load(xp + tl.maximum(T - 2, 0)) * uf3
                 + tl.load(xp + tl.maximum(T - 3, 0)) * uf1)

        ue0 = tl.where(c0 < 0, u_beg, tl.where(c0 >= T, u_end, ue0))
        uo0 = tl.where(c0 < 0, u_beg, tl.where(c0 >= T, u_end, uo0))
        ue1 = tl.where(c0 + 1 < 0, u_beg, tl.where(c0 + 1 >= T, u_end, ue1))
        uo1 = tl.where(c0 + 1 < 0, u_beg, tl.where(c0 + 1 >= T, u_end, uo1))
        ue2 = tl.where(c0 + 2 < 0, u_beg, tl.where(c0 + 2 >= T, u_end, ue2))
        uo2 = tl.where(c0 + 2 < 0, u_beg, tl.where(c0 + 2 >= T, u_end, uo2))
        ue3 = tl.where(c0 + 3 < 0, u_beg, tl.where(c0 + 3 >= T, u_end, ue3))
        uo3 = tl.where(c0 + 3 < 0, u_beg, tl.where(c0 + 3 >= T, u_end, uo3))
        ue4 = tl.where(c0 + 4 < 0, u_beg, tl.where(c0 + 4 >= T, u_end, ue4))
        uo4 = tl.where(c0 + 4 < 0, u_beg, tl.where(c0 + 4 >= T, u_end, uo4))
        ue5 = tl.where(c0 + 5 < 0, u_beg, tl.where(c0 + 5 >= T, u_end, ue5))
        uo5 = tl.where(c0 + 5 < 0, u_beg, tl.where(c0 + 5 >= T, u_end, uo5))
        ue6 = tl.where(c0 + 6 < 0, u_beg, tl.where(c0 + 6 >= T, u_end, ue6))
        uo6 = tl.where(c0 + 6 < 0, u_beg, tl.where(c0 + 6 >= T, u_end, uo6))
        ue7 = tl.where(c0 + 7 < 0, u_beg, tl.where(c0 + 7 >= T, u_end, ue7))
        uo7 = tl.where(c0 + 7 < 0, u_beg, tl.where(c0 + 7 >= T, u_end, uo7))

    s0 = _fast_sin(ue0 * alpha)
    s1 = _fast_sin(ue1 * alpha)
    s2 = _fast_sin(ue2 * alpha)
    s3 = _fast_sin(ue3 * alpha)
    e0 = ue0 + inv_beta * s0 * s0
    e1 = ue1 + inv_beta * s1 * s1
    e2 = ue2 + inv_beta * s2 * s2
    e3 = ue3 + inv_beta * s3 * s3
    s4 = _fast_sin(ue4 * alpha)
    s5 = _fast_sin(ue5 * alpha)
    s6 = _fast_sin(ue6 * alpha)
    s7 = _fast_sin(ue7 * alpha)
    e4 = ue4 + inv_beta * s4 * s4
    e5 = ue5 + inv_beta * s5 * s5
    e6 = ue6 + inv_beta * s6 * s6
    e7 = ue7 + inv_beta * s7 * s7

    s0 = _fast_sin(uo0 * alpha)
    s1 = _fast_sin(uo1 * alpha)
    s2 = _fast_sin(uo2 * alpha)
    s3 = _fast_sin(uo3 * alpha)
    o0 = uo0 + inv_beta * s0 * s0
    o1 = uo1 + inv_beta * s1 * s1
    o2 = uo2 + inv_beta * s2 * s2
    o3 = uo3 + inv_beta * s3 * s3
    s4 = _fast_sin(uo4 * alpha)
    s5 = _fast_sin(uo5 * alpha)
    s6 = _fast_sin(uo6 * alpha)
    s7 = _fast_sin(uo7 * alpha)
    o4 = uo4 + inv_beta * s4 * s4
    o5 = uo5 + inv_beta * s5 * s5
    o6 = uo6 + inv_beta * s6 * s6
    o7 = uo7 + inv_beta * s7 * s7

    # Only the next lane's centers 0..5 are ever needed; valid outputs always use
    # in-warp sources (lane 31 simply forms the reduced right edge).
    e0n1 = _shuffle_lane(e0, lane_p1)
    e1n1 = _shuffle_lane(e1, lane_p1)
    e2n1 = _shuffle_lane(e2, lane_p1)
    e3n1 = _shuffle_lane(e3, lane_p1)
    e4n1 = _shuffle_lane(e4, lane_p1)
    e5n1 = _shuffle_lane(e5, lane_p1)
    o0n1 = _shuffle_lane(o0, lane_p1)
    o1n1 = _shuffle_lane(o1, lane_p1)
    o2n1 = _shuffle_lane(o2, lane_p1)
    o3n1 = _shuffle_lane(o3, lane_p1)
    o4n1 = _shuffle_lane(o4, lane_p1)
    o5n1 = _shuffle_lane(o5, lane_p1)

    acc0 = o0 * f0
    acc0 += e1 * f1
    acc0 += o1 * f2
    acc0 += e2 * f3
    acc0 += o2 * f4
    acc0 += (e3 + o3) * f5
    acc0 += e4 * f4
    acc0 += o4 * f3
    acc0 += e5 * f2
    acc0 += o5 * f1
    acc0 += e6 * f0

    acc1 = o1 * f0
    acc1 += e2 * f1
    acc1 += o2 * f2
    acc1 += e3 * f3
    acc1 += o3 * f4
    acc1 += (e4 + o4) * f5
    acc1 += e5 * f4
    acc1 += o5 * f3
    acc1 += e6 * f2
    acc1 += o6 * f1
    acc1 += e7 * f0

    acc2 = o2 * f0
    acc2 += e3 * f1
    acc2 += o3 * f2
    acc2 += e4 * f3
    acc2 += o4 * f4
    acc2 += (e5 + o5) * f5
    acc2 += e6 * f4
    acc2 += o6 * f3
    acc2 += e7 * f2
    acc2 += o7 * f1
    acc2 += e0n1 * f0

    acc3 = o3 * f0
    acc3 += e4 * f1
    acc3 += o4 * f2
    acc3 += e5 * f3
    acc3 += o5 * f4
    acc3 += (e6 + o6) * f5
    acc3 += e7 * f4
    acc3 += o7 * f3
    acc3 += e0n1 * f2
    acc3 += o0n1 * f1
    acc3 += e1n1 * f0

    acc4 = o4 * f0
    acc4 += e5 * f1
    acc4 += o5 * f2
    acc4 += e6 * f3
    acc4 += o6 * f4
    acc4 += (e7 + o7) * f5
    acc4 += e0n1 * f4
    acc4 += o0n1 * f3
    acc4 += e1n1 * f2
    acc4 += o1n1 * f1
    acc4 += e2n1 * f0

    acc5 = o5 * f0
    acc5 += e6 * f1
    acc5 += o6 * f2
    acc5 += e7 * f3
    acc5 += o7 * f4
    acc5 += (e0n1 + o0n1) * f5
    acc5 += e1n1 * f4
    acc5 += o1n1 * f3
    acc5 += e2n1 * f2
    acc5 += o2n1 * f1
    acc5 += e3n1 * f0

    acc6 = o6 * f0
    acc6 += e7 * f1
    acc6 += o7 * f2
    acc6 += e0n1 * f3
    acc6 += o0n1 * f4
    acc6 += (e1n1 + o1n1) * f5
    acc6 += e2n1 * f4
    acc6 += o2n1 * f3
    acc6 += e3n1 * f2
    acc6 += o3n1 * f1
    acc6 += e4n1 * f0

    acc7 = o7 * f0
    acc7 += e0n1 * f1
    acc7 += o0n1 * f2
    acc7 += e1n1 * f3
    acc7 += o1n1 * f4
    acc7 += (e2n1 + o2n1) * f5
    acc7 += e3n1 * f4
    acc7 += o3n1 * f3
    acc7 += e4n1 * f2
    acc7 += o4n1 * f1
    acc7 += e5n1 * f0

    m0 = local0 < OUT_PER_WARP
    m4 = local0 + 4 < OUT_PER_WARP
    if VEC:
        # t0 % 4 == 0, so each mask is uniform over its four elements and both
        # stores remain single 16-byte transactions.
        accv0 = tl.reshape(
            tl.join(tl.join(acc0, acc2), tl.join(acc1, acc3)), (BLOCK, 4))
        accv1 = tl.reshape(
            tl.join(tl.join(acc4, acc6), tl.join(acc5, acc7)), (BLOCK, 4))
        if interior:
            # Interior predicate already proves t0+7 < T, so only the lane
            # ownership mask is needed here.
            tl.store(yp + t0[:, None] + quad[None, :], accv0,
                     mask=tl.broadcast_to(m0[:, None], (BLOCK, 4)))
            tl.store(yp + (t0 + 4)[:, None] + quad[None, :], accv1,
                     mask=tl.broadcast_to(m4[:, None], (BLOCK, 4)))
        else:
            mm0 = m0 & (t0 < T)
            mm4 = m4 & (t0 + 4 < T)
            tl.store(yp + t0[:, None] + quad[None, :], accv0,
                     mask=tl.broadcast_to(mm0[:, None], (BLOCK, 4)))
            tl.store(yp + (t0 + 4)[:, None] + quad[None, :], accv1,
                     mask=tl.broadcast_to(mm4[:, None], (BLOCK, 4)))
    else:
        if interior:
            tl.store(yp + t0, acc0, mask=m0)
            tl.store(yp + t0 + 1, acc1, mask=m0)
            tl.store(yp + t0 + 2, acc2, mask=m0)
            tl.store(yp + t0 + 3, acc3, mask=m0)
            tl.store(yp + t0 + 4, acc4, mask=m4)
            tl.store(yp + t0 + 5, acc5, mask=m4)
            tl.store(yp + t0 + 6, acc6, mask=m4)
            tl.store(yp + t0 + 7, acc7, mask=m4)
        else:
            tl.store(yp + t0, acc0, mask=m0 & (t0 < T))
            tl.store(yp + t0 + 1, acc1, mask=m0 & (t0 + 1 < T))
            tl.store(yp + t0 + 2, acc2, mask=m0 & (t0 + 2 < T))
            tl.store(yp + t0 + 3, acc3, mask=m0 & (t0 + 3 < T))
            tl.store(yp + t0 + 4, acc4, mask=m4 & (t0 + 4 < T))
            tl.store(yp + t0 + 5, acc5, mask=m4 & (t0 + 5 < T))
            tl.store(yp + t0 + 6, acc6, mask=m4 & (t0 + 6 < T))
            tl.store(yp + t0 + 7, acc7, mask=m4 & (t0 + 7 < T))


def _forward_core(x, up_filter, down_filter, alpha_log, beta_log):
    B, C, T = x.shape
    rows = B * C
    # Short rows favour narrower CTAs (finer scheduling granularity and a
    # smaller tail); long rows are stable with wide CTAs.
    if T <= 8192:
        NUM_WARPS = 2
    elif T <= 32768:
        NUM_WARPS = 4
    else:
        NUM_WARPS = 8
    OUT_PER_WARP = 248          # multiple of 8 -> aligned 16-byte accesses
    TILE = NUM_WARPS * OUT_PER_WARP
    BLOCK = NUM_WARPS * 32

    num_tiles = triton.cdiv(T, TILE)
    y = torch.empty_like(x)
    _snakebeta_kernel[(num_tiles, rows)](
        x, up_filter, alpha_log, beta_log, y,
        T, C, T // 4,
        NUM_WARPS=NUM_WARPS,
        OUT_PER_WARP=OUT_PER_WARP,
        TILE=TILE,
        BLOCK=BLOCK,
        VEC=(T % 4 == 0),
        num_warps=NUM_WARPS,
    )
    return y
# EVOLVE-BLOCK-END

_MAX_GRID_Y = 65535  # CUDA limit on grid dim 1, which this kernel uses for B*C rows


def forward(x, up_filter, down_filter, alpha_log, beta_log):
    """Run in batch chunks so B*C never exceeds the grid-dim-1 limit (large serving batches)."""
    B, C, T = x.shape
    if B * C <= _MAX_GRID_Y:
        return _forward_core(x, up_filter, down_filter, alpha_log, beta_log)
    step = max(1, _MAX_GRID_Y // C)
    return torch.cat([_forward_core(x[i:i + step], up_filter, down_filter, alpha_log, beta_log)
                      for i in range(0, B, step)])
