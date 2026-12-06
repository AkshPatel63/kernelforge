# EVOLVE-BLOCK-START
# IDEA: persistent fused polyphase resampling and SnakeBeta kernel.
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_snakebeta_kernel(
    x, up_filter, down_filter, alpha_log, beta_log, y, scratch,
    T, C, num_tasks, num_tiles,
    BLOCK: tl.constexpr,
    OUT_PER_TILE: tl.constexpr,
    SCRATCH: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    scratch_base = pid * SCRATCH

    task = pid
    while task < num_tasks:
        row = task // num_tiles
        tile = task - row * num_tiles
        channel = row % C
        t0 = tile * OUT_PER_TILE
        base = row.to(tl.int64) * T

        # The scratch element m represents intermediate sample
        # n = 2*t0 - 5 + m. Clamping n implements both replicate pads.
        lanes = tl.arange(0, SCRATCH)
        n = 2 * t0 - 5 + lanes
        n = tl.minimum(tl.maximum(n, 0), 2 * T - 1)
        i = n >> 1
        parity = n & 1

        # After the 15-sample crop, even n uses odd up-filter taps and
        # odd n uses even taps. This is the direct six-tap polyphase form.
        u = tl.zeros((SCRATCH,), dtype=tl.float32)
        for r in range(6):
            x_index = i + 2 + parity - r
            x_index = tl.minimum(tl.maximum(x_index, 0), T - 1)
            tap = 2 * r + 1 - parity
            xv = tl.load(x + base + x_index)
            wv = tl.load(up_filter + tap)
            u += xv * wv
        u = 2.0 * u

        alpha = tl.exp(tl.load(alpha_log + channel))
        inv_beta = 1.0 / (tl.exp(tl.load(beta_log + channel)) + 1e-9)
        s = tl.sin(u * alpha)
        v = u + inv_beta * s * s
        tl.store(scratch + scratch_base + lanes, v)

        # The scratch allocation is private to this CTA, but is backed by
        # global memory; synchronization makes all stores visible CTA-wide.
        tl.debug_barrier()

        out_lanes = tl.arange(0, BLOCK)
        out_t = t0 + out_lanes
        valid = (out_lanes < OUT_PER_TILE) & (out_t < T)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        scratch_indices = 2 * out_lanes
        for k in range(12):
            vk = tl.load(
                scratch + scratch_base + scratch_indices + k,
                mask=valid,
                other=0.0,
            )
            wk = tl.load(down_filter + k)
            acc += vk * wk
        tl.store(y + base + out_t, acc, mask=valid)

        # Prevent a fast warp from overwriting scratch while another warp is
        # still consuming the preceding tile.
        tl.debug_barrier()
        task += num_programs


def forward(x, up_filter, down_filter, alpha_log, beta_log):
    B, C, T = x.shape
    BLOCK = 256
    OUT_PER_TILE = 251
    SCRATCH = 512

    num_tiles = triton.cdiv(T, OUT_PER_TILE)
    num_tasks = B * C * num_tiles
    num_programs = min(264, num_tasks)

    y = torch.empty_like(x)
    scratch = torch.empty(
        (num_programs, SCRATCH), device=x.device, dtype=torch.float32
    )
    _fused_snakebeta_kernel[(num_programs,)](
        x, up_filter, down_filter, alpha_log, beta_log, y, scratch,
        T, C, num_tasks, num_tiles,
        BLOCK=BLOCK,
        OUT_PER_TILE=OUT_PER_TILE,
        SCRATCH=SCRATCH,
        num_warps=8,
    )
    return y
# EVOLVE-BLOCK-END