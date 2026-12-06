# EVOLVE-BLOCK-START
# IDEA: warp-shuffle register-resident polyphase upsample + SnakeBeta + downsample,
#       with a cheap range-reduced sin.approx and a 2D grid (tile, row).
import torch
import triton
import triton.language as tl


@triton.jit
def _fast_sin(y):
    # Reduce y to r in [-pi, pi] using a hi/lo split of 2*pi so the reduction is
    # accurate for |y| up to ~1e8, then evaluate with the SFU sine (~2^-20.5).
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
    # Bit-preserving 32-bit intra-warp shuffle. Valid output lanes never request
    # a source outside their warp; sources for inactive lanes are immaterial.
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
def _snakebeta_kernel(
    x, up_filter, down_filter, alpha_log, beta_log, y,
    T, C,
    NUM_WARPS: tl.constexpr,
    OUT_PER_WARP: tl.constexpr,
    TILE: tl.constexpr,
):
    # Two-dimensional grid: (flattened row index B*C, tile index along T).
    row = tl.program_id(0)
    pid_tile = tl.program_id(1)
    channel = row % C
    base = row.to(tl.int64) * T
    tile_start = pid_tile * TILE

    index = tl.arange(0, NUM_WARPS * 32)
    warp = index // 32
    lane = index % 32

    # Center t represents intermediate samples 2*t and 2*t+1. The three
    # positions on either side supply the downsampling halo.
    t = tile_start + warp * OUT_PER_WARP + lane - 3

    if (tile_start >= 6) & (tile_start + TILE + 5 < T):
        # Interior tiles need no clamping. Seven consecutive x values are shared
        # by the even and odd polyphase branches, replacing twelve loads.
        xm3 = tl.load(x + base + t - 3)
        xm2 = tl.load(x + base + t - 2)
        xm1 = tl.load(x + base + t - 1)
        x0 = tl.load(x + base + t)
        xp1 = tl.load(x + base + t + 1)
        xp2 = tl.load(x + base + t + 2)
        xp3 = tl.load(x + base + t + 3)

        f0 = tl.load(up_filter + 0)
        f1 = tl.load(up_filter + 1)
        f2 = tl.load(up_filter + 2)
        f3 = tl.load(up_filter + 3)
        f4 = tl.load(up_filter + 4)
        f5 = tl.load(up_filter + 5)
        f6 = tl.load(up_filter + 6)
        f7 = tl.load(up_filter + 7)
        f8 = tl.load(up_filter + 8)
        f9 = tl.load(up_filter + 9)
        f10 = tl.load(up_filter + 10)
        f11 = tl.load(up_filter + 11)

        ue = xp2 * f1
        ue += xp1 * f3
        ue += x0 * f5
        ue += xm1 * f7
        ue += xm2 * f9
        ue += xm3 * f11

        uo = xp3 * f0
        uo += xp2 * f2
        uo += xp1 * f4
        uo += x0 * f6
        uo += xm1 * f8
        uo += xm2 * f10

        ue = 2.0 * ue
        uo = 2.0 * uo
    else:
        # General boundary path: clamping n implements the replicate padding
        # around the cropped 2T-sample intermediate, including tiny inputs.
        ne = tl.minimum(tl.maximum(2 * t, 0), 2 * T - 1)
        no = tl.minimum(tl.maximum(2 * t + 1, 0), 2 * T - 1)
        ie = ne >> 1
        io = no >> 1
        pe = ne & 1
        po = no & 1

        ue = tl.zeros((NUM_WARPS * 32,), dtype=tl.float32)
        uo = tl.zeros((NUM_WARPS * 32,), dtype=tl.float32)
        for r in tl.static_range(6):
            xe_index = ie + 2 + pe - r
            xo_index = io + 2 + po - r
            xe_index = tl.minimum(tl.maximum(xe_index, 0), T - 1)
            xo_index = tl.minimum(tl.maximum(xo_index, 0), T - 1)
            xe = tl.load(x + base + xe_index)
            xo = tl.load(x + base + xo_index)
            we = tl.load(up_filter + 2 * r + 1 - pe)
            wo = tl.load(up_filter + 2 * r + 1 - po)
            ue += xe * we
            uo += xo * wo
        ue = 2.0 * ue
        uo = 2.0 * uo

    alpha = tl.exp(tl.load(alpha_log + channel))
    inv_beta = 1.0 / (tl.exp(tl.load(beta_log + channel)) + 1e-9)

    se = _fast_sin(ue * alpha)
    so = _fast_sin(uo * alpha)
    even = ue + inv_beta * se * se
    odd = uo + inv_beta * so * so

    # For output t, taps 0..11 consume:
    # O[t-3], E[t-2], O[t-2], E[t-1], O[t-1], E[t], O[t],
    # E[t+1], O[t+1], E[t+2], O[t+2], E[t+3].
    lane_m3 = lane - 3
    lane_m2 = lane - 2
    lane_m1 = lane - 1
    lane_p1 = lane + 1
    lane_p2 = lane + 2
    lane_p3 = lane + 3

    odd_m3 = _shuffle_lane(odd, lane_m3)
    even_m2 = _shuffle_lane(even, lane_m2)
    odd_m2 = _shuffle_lane(odd, lane_m2)
    even_m1 = _shuffle_lane(even, lane_m1)
    odd_m1 = _shuffle_lane(odd, lane_m1)
    even_p1 = _shuffle_lane(even, lane_p1)
    odd_p1 = _shuffle_lane(odd, lane_p1)
    even_p2 = _shuffle_lane(even, lane_p2)
    odd_p2 = _shuffle_lane(odd, lane_p2)
    even_p3 = _shuffle_lane(even, lane_p3)

    d0 = tl.load(down_filter + 0)
    d1 = tl.load(down_filter + 1)
    d2 = tl.load(down_filter + 2)
    d3 = tl.load(down_filter + 3)
    d4 = tl.load(down_filter + 4)
    d5 = tl.load(down_filter + 5)
    d6 = tl.load(down_filter + 6)
    d7 = tl.load(down_filter + 7)
    d8 = tl.load(down_filter + 8)
    d9 = tl.load(down_filter + 9)
    d10 = tl.load(down_filter + 10)
    d11 = tl.load(down_filter + 11)

    acc = odd_m3 * d0
    acc += even_m2 * d1
    acc += odd_m2 * d2
    acc += even_m1 * d3
    acc += odd_m1 * d4
    acc += even * d5
    acc += odd * d6
    acc += even_p1 * d7
    acc += odd_p1 * d8
    acc += even_p2 * d9
    acc += odd_p2 * d10
    acc += even_p3 * d11

    valid = (lane >= 3) & (lane <= 28) & (t < T)
    tl.store(y + base + t, acc, mask=valid)


def forward(x, up_filter, down_filter, alpha_log, beta_log):
    B, C, T = x.shape
    NUM_WARPS = 8
    OUT_PER_WARP = 26
    TILE = NUM_WARPS * OUT_PER_WARP  # 208 outputs per CTA

    num_tiles = triton.cdiv(T, TILE)
    y = torch.empty_like(x)
    grid = (B * C, num_tiles)  # rows on dim 0 (limit 2^31-1), tiles on dim 1
    _snakebeta_kernel[grid](
        x, up_filter, down_filter, alpha_log, beta_log, y,
        T, C,
        NUM_WARPS=NUM_WARPS,
        OUT_PER_WARP=OUT_PER_WARP,
        TILE=TILE,
        num_warps=NUM_WARPS,
    )
    return y
# EVOLVE-BLOCK-END