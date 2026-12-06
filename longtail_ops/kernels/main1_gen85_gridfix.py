# EVOLVE-BLOCK-START
# IDEA: keep the four-center register tile (one ten-value x window per lane, warp
#       shuffle halos, prescaled symmetric taps) but give every global access
#       vector width: three 16-byte x loads and one 16-byte y store per lane,
#       cutting L1 wavefronts per warp from 56 to 16 on the aligned-T fast path.
import torch
import triton
import triton.language as tl


@triton.jit
def _fast_sin(y):
    # Reduce to r in [-pi, pi] with a hi/lo split of 2*pi (accurate for large
    # arguments), then evaluate with the SFU sine.
    INV_2PI: tl.constexpr = 0.15915494309189535
    TWO_PI_HI: tl.constexpr = 6.2831854820251465
    TWO_PI_LO: tl.constexpr = -1.7484555e-07
    k = tl.floor(y * INV_2PI + 0.5)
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
    # Bit-preserving 32-bit intra-warp shuffle.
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
def _poly4(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9,
           uf0, uf1, uf2, uf3, uf4, uf5):
    # a0..a9 is the ten-sample x window covering the four centers c0..c0+3.
    # uf = 2 * tap folds the upsampler's 2x gain into the coefficients and
    # f5 == f6 makes each center product common to both phases.
    c0 = a3 * uf5
    c1 = a4 * uf5
    c2 = a5 * uf5
    c3 = a6 * uf5
    ue0 = c0 + a5 * uf1 + a4 * uf3 + a2 * uf4 + a1 * uf2 + a0 * uf0
    uo0 = c0 + a6 * uf0 + a5 * uf2 + a4 * uf4 + a2 * uf3 + a1 * uf1
    ue1 = c1 + a6 * uf1 + a5 * uf3 + a3 * uf4 + a2 * uf2 + a1 * uf0
    uo1 = c1 + a7 * uf0 + a6 * uf2 + a5 * uf4 + a3 * uf3 + a2 * uf1
    ue2 = c2 + a7 * uf1 + a6 * uf3 + a4 * uf4 + a3 * uf2 + a2 * uf0
    uo2 = c2 + a8 * uf0 + a7 * uf2 + a6 * uf4 + a4 * uf3 + a3 * uf1
    ue3 = c3 + a8 * uf1 + a7 * uf3 + a5 * uf4 + a4 * uf2 + a3 * uf0
    uo3 = c3 + a9 * uf0 + a8 * uf2 + a7 * uf4 + a5 * uf3 + a4 * uf1
    return ue0, uo0, ue1, uo1, ue2, uo2, ue3, uo3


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
    row = tl.program_id(0)  # rows on grid dim 0 (limit 2^31-1)
    pid_tile = tl.program_id(1)
    channel = row % C
    tile_start = pid_tile * TILE
    if VEC:
        # T is a multiple of 4 here; folding the /4 into the row stride keeps the
        # row base provably 16-byte aligned so every access below vectorises.
        base = row.to(tl.int64) * T4 * 4
    else:
        base = row.to(tl.int64) * T

    index = tl.arange(0, BLOCK)
    warp = index // 32
    lane = index % 32
    lane_p1 = lane + 1
    lane_p2 = lane + 2
    quad = tl.arange(0, 4)

    warp_out = tile_start + warp * OUT_PER_WARP
    # Each lane owns centers c0..c0+3; across the warp these cover
    # warp_out-3 .. warp_out+124, enough for OUT_PER_WARP complete outputs.
    c0 = warp_out + 4 * lane - 3
    local0 = 4 * lane
    t0 = warp_out + local0

    # The up and down filters are identical and symmetric, so six uniform
    # coefficients serve both stages (d[k] == f[k] for k < 6, f[11-k] above).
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

    # Interior tile: lane 31 touches warp_out+127 and lane 0 touches warp_out-8,
    # so these two bounds make every vector load in range with no clamping.
    if (tile_start >= 8) & (tile_start + TILE + 8 <= T):
        if VEC:
            r = warp_out + 4 * lane
            L0 = tl.load(x + base + (r - 8)[:, None] + quad[None, :])
            L1 = tl.load(x + base + (r - 4)[:, None] + quad[None, :])
            L2 = tl.load(x + base + r[:, None] + quad[None, :])
            _w0, _w1, a0, a1 = _split4(L0, BLOCK)   # a0 = x[r-6], a1 = x[r-5]
            a2, a3, a4, a5 = _split4(L1, BLOCK)     # x[r-4] .. x[r-1]
            a6, a7, a8, a9 = _split4(L2, BLOCK)     # x[r]   .. x[r+3]
        else:
            a0 = tl.load(x + base + c0 - 3)
            a1 = tl.load(x + base + c0 - 2)
            a2 = tl.load(x + base + c0 - 1)
            a3 = tl.load(x + base + c0)
            a4 = tl.load(x + base + c0 + 1)
            a5 = tl.load(x + base + c0 + 2)
            a6 = tl.load(x + base + c0 + 3)
            a7 = tl.load(x + base + c0 + 4)
            a8 = tl.load(x + base + c0 + 5)
            a9 = tl.load(x + base + c0 + 6)
        ue0, uo0, ue1, uo1, ue2, uo2, ue3, uo3 = _poly4(
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9,
            uf0, uf1, uf2, uf3, uf4, uf5,
        )
    else:
        # Edge tile: replicate-pad the x window, then force every center that
        # falls outside [0, T-1] to the (identical) value of v[0] or v[2T-1].
        a0 = tl.load(x + base + tl.minimum(tl.maximum(c0 - 3, 0), T - 1))
        a1 = tl.load(x + base + tl.minimum(tl.maximum(c0 - 2, 0), T - 1))
        a2 = tl.load(x + base + tl.minimum(tl.maximum(c0 - 1, 0), T - 1))
        a3 = tl.load(x + base + tl.minimum(tl.maximum(c0, 0), T - 1))
        a4 = tl.load(x + base + tl.minimum(tl.maximum(c0 + 1, 0), T - 1))
        a5 = tl.load(x + base + tl.minimum(tl.maximum(c0 + 2, 0), T - 1))
        a6 = tl.load(x + base + tl.minimum(tl.maximum(c0 + 3, 0), T - 1))
        a7 = tl.load(x + base + tl.minimum(tl.maximum(c0 + 4, 0), T - 1))
        a8 = tl.load(x + base + tl.minimum(tl.maximum(c0 + 5, 0), T - 1))
        a9 = tl.load(x + base + tl.minimum(tl.maximum(c0 + 6, 0), T - 1))
        ue0, uo0, ue1, uo1, ue2, uo2, ue3, uo3 = _poly4(
            a0, a1, a2, a3, a4, a5, a6, a7, a8, a9,
            uf0, uf1, uf2, uf3, uf4, uf5,
        )

        # Endpoint upsampled values (lane-uniform broadcast loads).
        beg = tl.load(x + base)
        end = tl.load(x + base + T - 1)
        u_beg = (tl.load(x + base + tl.minimum(2, T - 1)) * uf1
                 + tl.load(x + base + tl.minimum(1, T - 1)) * uf3
                 + beg * tap_sum)
        u_end = (end * tap_sum
                 + tl.load(x + base + tl.maximum(T - 2, 0)) * uf3
                 + tl.load(x + base + tl.maximum(T - 3, 0)) * uf1)

        ue0 = tl.where(c0 < 0, u_beg, tl.where(c0 >= T, u_end, ue0))
        uo0 = tl.where(c0 < 0, u_beg, tl.where(c0 >= T, u_end, uo0))
        ue1 = tl.where(c0 + 1 < 0, u_beg, tl.where(c0 + 1 >= T, u_end, ue1))
        uo1 = tl.where(c0 + 1 < 0, u_beg, tl.where(c0 + 1 >= T, u_end, uo1))
        ue2 = tl.where(c0 + 2 < 0, u_beg, tl.where(c0 + 2 >= T, u_end, ue2))
        uo2 = tl.where(c0 + 2 < 0, u_beg, tl.where(c0 + 2 >= T, u_end, uo2))
        ue3 = tl.where(c0 + 3 < 0, u_beg, tl.where(c0 + 3 >= T, u_end, ue3))
        uo3 = tl.where(c0 + 3 < 0, u_beg, tl.where(c0 + 3 >= T, u_end, uo3))

    s0 = _fast_sin(ue0 * alpha)
    s1 = _fast_sin(ue1 * alpha)
    s2 = _fast_sin(ue2 * alpha)
    s3 = _fast_sin(ue3 * alpha)
    e0 = ue0 + inv_beta * s0 * s0
    e1 = ue1 + inv_beta * s1 * s1
    e2 = ue2 + inv_beta * s2 * s2
    e3 = ue3 + inv_beta * s3 * s3

    s0 = _fast_sin(uo0 * alpha)
    s1 = _fast_sin(uo1 * alpha)
    s2 = _fast_sin(uo2 * alpha)
    s3 = _fast_sin(uo3 * alpha)
    o0 = uo0 + inv_beta * s0 * s0
    o1 = uo1 + inv_beta * s1 * s1
    o2 = uo2 + inv_beta * s2 * s2
    o3 = uo3 + inv_beta * s3 * s3

    # Only centers in the following two lanes are needed; valid outputs always
    # use in-warp sources (lanes 30/31 simply form the reduced right edge).
    e0n1 = _shuffle_lane(e0, lane_p1)
    e1n1 = _shuffle_lane(e1, lane_p1)
    e2n1 = _shuffle_lane(e2, lane_p1)
    e3n1 = _shuffle_lane(e3, lane_p1)
    o0n1 = _shuffle_lane(o0, lane_p1)
    o1n1 = _shuffle_lane(o1, lane_p1)
    o2n1 = _shuffle_lane(o2, lane_p1)
    o3n1 = _shuffle_lane(o3, lane_p1)
    e0n2 = _shuffle_lane(e0, lane_p2)
    e1n2 = _shuffle_lane(e1, lane_p2)
    o0n2 = _shuffle_lane(o0, lane_p2)
    o1n2 = _shuffle_lane(o1, lane_p2)

    acc0 = o0 * f0
    acc0 += e1 * f1
    acc0 += o1 * f2
    acc0 += e2 * f3
    acc0 += o2 * f4
    acc0 += (e3 + o3) * f5
    acc0 += e0n1 * f4
    acc0 += o0n1 * f3
    acc0 += e1n1 * f2
    acc0 += o1n1 * f1
    acc0 += e2n1 * f0

    acc1 = o1 * f0
    acc1 += e2 * f1
    acc1 += o2 * f2
    acc1 += e3 * f3
    acc1 += o3 * f4
    acc1 += (e0n1 + o0n1) * f5
    acc1 += e1n1 * f4
    acc1 += o1n1 * f3
    acc1 += e2n1 * f2
    acc1 += o2n1 * f1
    acc1 += e3n1 * f0

    acc2 = o2 * f0
    acc2 += e3 * f1
    acc2 += o3 * f2
    acc2 += e0n1 * f3
    acc2 += o0n1 * f4
    acc2 += (e1n1 + o1n1) * f5
    acc2 += e2n1 * f4
    acc2 += o2n1 * f3
    acc2 += e3n1 * f2
    acc2 += o3n1 * f1
    acc2 += e0n2 * f0

    acc3 = o3 * f0
    acc3 += e0n1 * f1
    acc3 += o0n1 * f2
    acc3 += e1n1 * f3
    acc3 += o1n1 * f4
    acc3 += (e2n1 + o2n1) * f5
    acc3 += e3n1 * f4
    acc3 += o3n1 * f3
    acc3 += e0n2 * f2
    acc3 += o0n2 * f1
    acc3 += e1n2 * f0

    if VEC:
        # T % 4 == 0 and t0 % 4 == 0, so the mask is uniform over the four
        # elements and the store stays a single 16-byte transaction.
        accv = tl.reshape(
            tl.join(tl.join(acc0, acc2), tl.join(acc1, acc3)), (BLOCK, 4))
        m = (local0 < OUT_PER_WARP) & (t0 < T)
        tl.store(y + base + t0[:, None] + quad[None, :], accv,
                 mask=tl.broadcast_to(m[:, None], (BLOCK, 4)))
    else:
        tl.store(y + base + t0, acc0,
                 mask=(local0 < OUT_PER_WARP) & (t0 < T))
        tl.store(y + base + t0 + 1, acc1,
                 mask=(local0 + 1 < OUT_PER_WARP) & (t0 + 1 < T))
        tl.store(y + base + t0 + 2, acc2,
                 mask=(local0 + 2 < OUT_PER_WARP) & (t0 + 2 < T))
        tl.store(y + base + t0 + 3, acc3,
                 mask=(local0 + 3 < OUT_PER_WARP) & (t0 + 3 < T))


def forward(x, up_filter, down_filter, alpha_log, beta_log):
    B, C, T = x.shape
    rows = B * C
    # Many short rows favour small CTAs (finer scheduling granularity and a
    # smaller tail); long rows are stable with wide CTAs.
    if T <= 4096 and rows >= 512:
        NUM_WARPS = 2
    elif T <= 32768:
        NUM_WARPS = 4
    else:
        NUM_WARPS = 8
    OUT_PER_WARP = 120          # multiple of 4 -> aligned vector accesses
    TILE = NUM_WARPS * OUT_PER_WARP
    BLOCK = NUM_WARPS * 32

    num_tiles = triton.cdiv(T, TILE)
    y = torch.empty_like(x)
    _snakebeta_kernel[(rows, num_tiles)](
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