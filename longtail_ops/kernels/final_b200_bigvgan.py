# EVOLVE-BLOCK-START
# IDEA: keep the 8-center / tap-major / two-tile-persistent skeleton but fold the
#       2*alpha and 1/(2pi) scalings into one precomputed constant so each
#       SnakeBeta sample costs a single cos.approx plus one fma, and restore the
#       multiple_of alignment hint on the store base.
import torch
import triton
import triton.language as tl


@triton.jit
def _snake(u, a, a_inv2pi, h):
    # u + (1/beta) * sin^2(alpha*u)  ==  (u + h) - h*cos(2*alpha*u),  h = 1/(2*beta).
    # `a` already carries the factor 2 and `a_inv2pi` the 1/(2*pi), so the range
    # reduction needs one multiply and the reduced argument one fma.
    TWO_PI_HI: tl.constexpr = 6.2831854820251465
    TWO_PI_LO: tl.constexpr = -1.7484555e-07
    k = tl.inline_asm_elementwise(
        asm="cvt.rni.f32.f32 $0, $1;",
        constraints="=r,r",
        args=[u * a_inv2pi],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    r = u * a - k * TWO_PI_HI
    r = r - k * TWO_PI_LO
    q = tl.inline_asm_elementwise(
        asm="cos.approx.f32 $0, $1;",
        constraints="=r,r",
        args=[r],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return (u + h) - h * q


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
    lo, hi = tl.split(w)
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
def _snakebeta_tile(
    xp, yp, tile_start,
    f0, f1, f2, f3, f4, f5,
    uf0, uf1, uf2, uf3, uf4, uf5,
    tap_sum, alpha2, alpha2_inv2pi, h,
    T: tl.constexpr,
    OUT_PER_WARP: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    warp = index // 32
    lane = index % 32
    lane_p1 = lane + 1
    quad = tl.arange(0, 4)

    warp_out = tile_start + warp * OUT_PER_WARP
    # A lane owns centers c0..c0+7 and the eight outputs t0..t0+7 (= c0+3..c0+10),
    # so the halo only reaches into the next lane (its centers 0..5).
    c0 = warp_out + 8 * lane - 3
    local0 = 8 * lane
    t0 = warp_out + local0
    t0 = tl.multiple_of(t0, 8)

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

    # SnakeBeta as one cosine:  u + h - h*cos(2*alpha*u),  h = 0.5/beta.
    e0 = _snake(ue0, alpha2, alpha2_inv2pi, h)
    e1 = _snake(ue1, alpha2, alpha2_inv2pi, h)
    e2 = _snake(ue2, alpha2, alpha2_inv2pi, h)
    e3 = _snake(ue3, alpha2, alpha2_inv2pi, h)
    e4 = _snake(ue4, alpha2, alpha2_inv2pi, h)
    e5 = _snake(ue5, alpha2, alpha2_inv2pi, h)
    e6 = _snake(ue6, alpha2, alpha2_inv2pi, h)
    e7 = _snake(ue7, alpha2, alpha2_inv2pi, h)

    o0 = _snake(uo0, alpha2, alpha2_inv2pi, h)
    o1 = _snake(uo1, alpha2, alpha2_inv2pi, h)
    o2 = _snake(uo2, alpha2, alpha2_inv2pi, h)
    o3 = _snake(uo3, alpha2, alpha2_inv2pi, h)
    o4 = _snake(uo4, alpha2, alpha2_inv2pi, h)
    o5 = _snake(uo5, alpha2, alpha2_inv2pi, h)
    o6 = _snake(uo6, alpha2, alpha2_inv2pi, h)
    o7 = _snake(uo7, alpha2, alpha2_inv2pi, h)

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

    # Tap-major emission: interleave the eight independent accumulator chains so
    # the scheduler sees 8-way FMA ILP, while each accumulator keeps its exact
    # original addition order (bit-identical results).
    acc0 = o0 * f0
    acc1 = o1 * f0
    acc2 = o2 * f0
    acc3 = o3 * f0
    acc4 = o4 * f0
    acc5 = o5 * f0
    acc6 = o6 * f0
    acc7 = o7 * f0

    acc0 += e1 * f1
    acc1 += e2 * f1
    acc2 += e3 * f1
    acc3 += e4 * f1
    acc4 += e5 * f1
    acc5 += e6 * f1
    acc6 += e7 * f1
    acc7 += e0n1 * f1

    acc0 += o1 * f2
    acc1 += o2 * f2
    acc2 += o3 * f2
    acc3 += o4 * f2
    acc4 += o5 * f2
    acc5 += o6 * f2
    acc6 += o7 * f2
    acc7 += o0n1 * f2

    acc0 += e2 * f3
    acc1 += e3 * f3
    acc2 += e4 * f3
    acc3 += e5 * f3
    acc4 += e6 * f3
    acc5 += e7 * f3
    acc6 += e0n1 * f3
    acc7 += e1n1 * f3

    acc0 += o2 * f4
    acc1 += o3 * f4
    acc2 += o4 * f4
    acc3 += o5 * f4
    acc4 += o6 * f4
    acc5 += o7 * f4
    acc6 += o0n1 * f4
    acc7 += o1n1 * f4

    acc0 += (e3 + o3) * f5
    acc1 += (e4 + o4) * f5
    acc2 += (e5 + o5) * f5
    acc3 += (e6 + o6) * f5
    acc4 += (e7 + o7) * f5
    acc5 += (e0n1 + o0n1) * f5
    acc6 += (e1n1 + o1n1) * f5
    acc7 += (e2n1 + o2n1) * f5

    acc0 += e4 * f4
    acc1 += e5 * f4
    acc2 += e6 * f4
    acc3 += e7 * f4
    acc4 += e0n1 * f4
    acc5 += e1n1 * f4
    acc6 += e2n1 * f4
    acc7 += e3n1 * f4

    acc0 += o4 * f3
    acc1 += o5 * f3
    acc2 += o6 * f3
    acc3 += o7 * f3
    acc4 += o0n1 * f3
    acc5 += o1n1 * f3
    acc6 += o2n1 * f3
    acc7 += o3n1 * f3

    acc0 += e5 * f2
    acc1 += e6 * f2
    acc2 += e7 * f2
    acc3 += e0n1 * f2
    acc4 += e1n1 * f2
    acc5 += e2n1 * f2
    acc6 += e3n1 * f2
    acc7 += e4n1 * f2

    acc0 += o5 * f1
    acc1 += o6 * f1
    acc2 += o7 * f1
    acc3 += o0n1 * f1
    acc4 += o1n1 * f1
    acc5 += o2n1 * f1
    acc6 += o3n1 * f1
    acc7 += o4n1 * f1

    acc0 += e6 * f0
    acc1 += e7 * f0
    acc2 += e0n1 * f0
    acc3 += e1n1 * f0
    acc4 += e2n1 * f0
    acc5 += e3n1 * f0
    acc6 += e4n1 * f0
    acc7 += e5n1 * f0

    m0 = local0 < OUT_PER_WARP
    m4 = local0 + 4 < OUT_PER_WARP
    if VEC:
        # t0 % 8 == 0, so each mask is uniform over its four elements and both
        # stores remain single 16-byte transactions.
        accv0 = tl.reshape(
            tl.join(tl.join(acc0, acc2), tl.join(acc1, acc3)), (BLOCK, 4))
        accv1 = tl.reshape(
            tl.join(tl.join(acc4, acc6), tl.join(acc5, acc7)), (BLOCK, 4))
        if interior:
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


@triton.jit
def _snakebeta_kernel(x, up_filter, alpha_log, beta_log, y,
                      T: tl.constexpr, C: tl.constexpr, NW: tl.constexpr):
    # Every tile-geometry quantity is a compile-time function of (T, NW), so the
    # host call site stays at 5 tensors + 3 constexprs and the Python launch
    # cost -- which dominates the small shapes -- stays minimal.
    OUT_PER_WARP: tl.constexpr = 248
    TILE: tl.constexpr = NW * OUT_PER_WARP
    BLOCK: tl.constexpr = NW * 32
    NUM_TILES: tl.constexpr = (T + TILE - 1) // TILE
    CPR: tl.constexpr = (NUM_TILES + 1) // 2
    VEC: tl.constexpr = (T % 4 == 0)

    pid_tile = tl.program_id(0)
    row = tl.program_id(1)
    channel = row % C

    if VEC:
        base = row.to(tl.int64) * ((T // 4) * 4)
    else:
        base = row.to(tl.int64) * T
    xp = x + base
    yp = y + base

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
    alpha2 = 2.0 * alpha
    alpha2_inv2pi = alpha2 * 0.15915494309189535
    h = 0.5 * inv_beta

    _snakebeta_tile(
        xp, yp, pid_tile * TILE,
        f0, f1, f2, f3, f4, f5,
        uf0, uf1, uf2, uf3, uf4, uf5,
        tap_sum, alpha2, alpha2_inv2pi, h,
        T=T,
        OUT_PER_WARP=OUT_PER_WARP,
        TILE=TILE,
        BLOCK=BLOCK,
        VEC=VEC,
    )
    if NW >= 4:
        # Two-tile persistent walk: halves the CTA count (and therefore the
        # per-CTA filter-load / exp / rcp prologue) while still leaving plenty
        # of CTAs in flight for load balance.
        if pid_tile + CPR < NUM_TILES:
            _snakebeta_tile(
                xp, yp, (pid_tile + CPR) * TILE,
                f0, f1, f2, f3, f4, f5,
                uf0, uf1, uf2, uf3, uf4, uf5,
                tap_sum, alpha2, alpha2_inv2pi, h,
                T=T,
                OUT_PER_WARP=OUT_PER_WARP,
                TILE=TILE,
                BLOCK=BLOCK,
                VEC=VEC,
            )


def _forward_core(x, up_filter, down_filter, alpha_log, beta_log):
    B, C, T = x.shape
    rows = B * C

    # Narrow CTAs: the kernel is register-limited (~28 live snake/halo floats +
    # 8 accumulators), so 4 warps instead of 8 packs more resident warps per SM
    # on B200 while the two-tile persistent walk halves the per-CTA prologue.
    NW = 2 if T <= 8192 else 4

    TILE = NW * 248             # 248 = 8 * 31 -> aligned 16-byte accesses
    num_tiles = -(-T // TILE)
    grid_x = ((num_tiles + 1) >> 1) if NW >= 4 else num_tiles

    y = torch.empty_like(x)
    _snakebeta_kernel[(grid_x, rows)](
        x, up_filter, alpha_log, beta_log, y,
        T, C, NW,
        num_warps=NW,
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
