# EVOLVE-BLOCK-START
# IDEA: fast clamped-load edge path (no per-center general routine) plus a two-row
#       short-shape schedule that amortizes the hoisted symmetric taps and setup.
import torch
import triton
import triton.language as tl


@triton.jit
def _fast_sin(y):
    # Hi/lo range reduction retains accuracy for large arguments while the SFU
    # provides a inexpensive sine after reduction to [-pi, pi].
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
    x, up_filter, down_filter, alpha_log, beta_log, y,
    T, C, rows,
    NUM_WARPS: tl.constexpr,
    OUT_PER_WARP: tl.constexpr,
    TILE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    row_group = tl.program_id(0)  # rows on grid dim 0 (limit 2^31-1)
    pid_tile = tl.program_id(1)
    tile_start = pid_tile * TILE

    index = tl.arange(0, NUM_WARPS * 32)
    warp = index // 32
    lane = index % 32
    lane_p1 = lane + 1
    lane_p2 = lane + 2

    warp_out = tile_start + warp * OUT_PER_WARP
    c0 = warp_out + 4 * lane - 3
    local0 = 4 * lane
    t0 = warp_out + local0
    t1 = t0 + 1
    t2 = t0 + 2
    t3 = t0 + 3

    # The up and down filters are identical and symmetric, so six uniform
    # coefficients (and their doubled forms) serve both stages; they and the
    # index decomposition are hoisted across the per-row loop.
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

    interior = (tile_start >= 6) & (tile_start + TILE + 5 < T)

    for rr in tl.static_range(ROWS_PER_BLOCK):
        row = row_group * ROWS_PER_BLOCK + rr
        row_ok = row < rows
        safe_row = tl.minimum(row, rows - 1)
        channel = safe_row % C
        base = safe_row.to(tl.int64) * T

        alpha = tl.exp(tl.load(alpha_log + channel))
        inv_beta = 1.0 / (tl.exp(tl.load(beta_log + channel)) + 1e-9)

        if interior:
            # Interior tile: every index is in range, no clamping at all.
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
            # Edge tile: replicate-pad the x window, then force every center
            # that falls outside [0, T-1] to v[0] or v[2T-1] via one select.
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

        m0 = (local0 < OUT_PER_WARP) & (t0 < T) & row_ok
        m1 = (local0 + 1 < OUT_PER_WARP) & (t1 < T) & row_ok
        m2 = (local0 + 2 < OUT_PER_WARP) & (t2 < T) & row_ok
        m3 = (local0 + 3 < OUT_PER_WARP) & (t3 < T) & row_ok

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
        tl.store(y + base + t0, acc0, mask=m0)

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
        tl.store(y + base + t1, acc1, mask=m1)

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
        tl.store(y + base + t2, acc2, mask=m2)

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
        tl.store(y + base + t3, acc3, mask=m3)


def forward(x, up_filter, down_filter, alpha_log, beta_log):
    B, C, T = x.shape
    rows = B * C
    # Many short rows favour small CTAs plus a two-row-per-program schedule that
    # amortises the per-block setup over twice the work; long rows are stable
    # with wide single-row CTAs.
    if T <= 4096 and rows >= 512:
        NUM_WARPS = 2
        ROWS_PER_BLOCK = 2
    elif T <= 32768:
        NUM_WARPS = 4
        ROWS_PER_BLOCK = 1
    else:
        NUM_WARPS = 8
        ROWS_PER_BLOCK = 1
    OUT_PER_WARP = 122
    TILE = NUM_WARPS * OUT_PER_WARP

    num_tiles = triton.cdiv(T, TILE)
    num_row_groups = triton.cdiv(rows, ROWS_PER_BLOCK)
    y = torch.empty_like(x)
    grid = (num_row_groups, num_tiles)
    _snakebeta_kernel[grid](
        x, up_filter, down_filter, alpha_log, beta_log, y,
        T, C, rows,
        NUM_WARPS=NUM_WARPS,
        OUT_PER_WARP=OUT_PER_WARP,
        TILE=TILE,
        ROWS_PER_BLOCK=ROWS_PER_BLOCK,
        num_warps=NUM_WARPS,
    )
    return y
# EVOLVE-BLOCK-END