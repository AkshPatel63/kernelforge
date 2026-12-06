"""Multi-scale deformable attention sampling (MSDeformAttn, Deformable DETR).

The core op of the deformable-attention encoders/decoders in Grounding DINO, Mask2Former, Deformable DETR,
RT-DETR and friends: every (query, head) bilinearly samples P points on each of L feature levels and sums them
with attention weights. Hugging Face transformers runs it in pure PyTorch (a per-level F.grid_sample loop; the
custom CUDA kernel was removed from the library), where it is 26-32% of a Grounding DINO / Mask2Former forward on
an H100 and torch.compile only gains ~1.25x.

Baselines timed by the evaluator: eager PyTorch (the HF function, verbatim), torch.compile, and the original
hand-written CUDA kernel of the Deformable DETR authors (fundamentalvision/Deformable-DETR, models/ops, 2020).
Numerics: fp32. Inputs are generated with the spatial locality of the real models (queries sample near their own
reference point), because the op is gather-bound and its speed depends on that locality.
"""
import torch

from .base import Problem


def reference(value, spatial_shapes, sampling_locations, attention_weights):
    """transformers' multi_scale_deformable_attention (Mask2Former / Deformable DETR / Grounding DINO), verbatim.
    value: (N, S, H, D) fp32, S = sum(h*w); spatial_shapes: tuple of (h, w); sampling_locations: (N, Lq, H, L, P, 2)
    normalised (x, y); attention_weights: (N, Lq, H, L, P). Returns (N, Lq, H*D)."""
    import torch.nn as nn

    batch_size, _, num_heads, hidden_dim = value.shape
    _, num_queries, num_heads, num_levels, num_points, _ = sampling_locations.shape
    value_list = value.split([height * width for height, width in spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for level_id, (height, width) in enumerate(spatial_shapes):
        value_l_ = (
            value_list[level_id].flatten(2).transpose(1, 2).reshape(batch_size * num_heads, hidden_dim, height, width)
        )
        sampling_grid_l_ = sampling_grids[:, :, :, level_id].transpose(1, 2).flatten(0, 1)
        sampling_value_l_ = nn.functional.grid_sample(
            value_l_, sampling_grid_l_, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        sampling_value_list.append(sampling_value_l_)
    attention_weights = attention_weights.transpose(1, 2).reshape(
        batch_size * num_heads, 1, num_queries, num_levels * num_points
    )
    output = (
        (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights)
        .sum(-1)
        .view(batch_size, num_heads * hidden_dim, num_queries)
    )
    return output.transpose(1, 2).contiguous()


def make_inputs(shape, gen, device, dtype, dist):
    N, H, D, P = shape["N"], shape["H"], shape["D"], shape["P"]
    levels = tuple((int(h), int(w)) for h, w in shape["levels"])
    L = len(levels)
    S = sum(h * w for h, w in levels)
    Lq = shape["Lq"] or S  # Lq == 0: encoder-style, one query per feature location
    f32 = dict(generator=gen, device=device, dtype=torch.float32)
    value = torch.randn((N, S, H, D), **f32)
    wh = torch.tensor([(w, h) for h, w in levels], device=device, dtype=torch.float32)  # (L, 2) in (x, y) order
    if shape["Lq"] == 0:  # reference point = centre of the query's own pixel (as in the real encoders)
        pts = []
        for h, w in levels:
            ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
            pts.append(torch.stack(((xs.flatten() + 0.5) / w, (ys.flatten() + 0.5) / h), -1))
        ref = torch.cat(pts, 0)[None].expand(N, -1, -1)
    else:
        ref = torch.rand((N, Lq, 2), **f32)
    ref = ref[:, :, None, None, None, :]
    if dist == "normal":      # offsets of a few pixels in each level's own grid (real models: 8-22% land outside [0,1])
        loc = ref + torch.randn((N, Lq, H, L, P, 2), **f32) * 4.0 / wh[None, None, None, :, None, :]
    elif dist == "wide":      # no locality, many out-of-range samples, larger values
        loc = torch.rand((N, Lq, H, L, P, 2), **f32) * 2.0 - 0.5
        value = value * 5.0
    elif dist == "edge":      # samples exactly on pixel centres / pixel borders, including just outside the map
        k = torch.floor((ref + torch.randn((N, Lq, H, L, P, 2), **f32) * 4.0 / wh[None, None, None, :, None, :])
                        * wh[None, None, None, :, None, :])
        half = (torch.rand((N, Lq, H, L, P, 2), **f32) < 0.5).float() * 0.5
        loc = (k + half) / wh[None, None, None, :, None, :]
    else:
        raise ValueError(dist)
    aw = torch.softmax(torch.randn((N, Lq, H, L * P), **f32) * 1.5, -1).view(N, Lq, H, L, P)
    return value.to(dtype), levels, loc.to(dtype).contiguous(), aw.to(dtype).contiguous()


def bytes_moved(shape) -> int:
    """Lower bound on DRAM traffic: every input read once, the output written once (fp32). The op is gather-heavy
    (4 taps x L x P per query-head), so real kernels sit well above this bound; it is a yardstick, not a target."""
    S = sum(h * w for h, w in shape["levels"])
    Lq = shape["Lq"] or S
    N, H, D, P, L = shape["N"], shape["H"], shape["D"], shape["P"], len(shape["levels"])
    return 4 * (N * S * H * D + N * Lq * H * L * P * 3 + N * Lq * H * D)


def _ddetr_cuda_kernel():
    """The original Deformable DETR CUDA kernel (pre-built in the evaluation image), called without autograd."""
    import sys

    sys.path.append("/opt/Deformable-DETR/models/ops")
    import MultiScaleDeformableAttention as msda  # noqa: N813

    cache = {}

    def run(value, spatial_shapes, sampling_locations, attention_weights):
        key = (spatial_shapes, value.device)
        if key not in cache:  # the models pass these two small tensors in; do not charge their construction
            ss = torch.as_tensor(spatial_shapes, dtype=torch.long, device=value.device)
            cache[key] = (ss, torch.cat((ss.new_zeros(1), (ss[:, 0] * ss[:, 1]).cumsum(0)[:-1])))
        ss, lsi = cache[key]
        return msda.ms_deform_attn_forward(value, ss, lsi, sampling_locations, attention_weights, int(value.shape[0]))

    return run


def _compile_max_autotune():
    return torch.compile(reference, dynamic=False, mode="max-autotune-no-cudagraphs")


SEED_SRC = '''\
# IDEA: baseline, the Hugging Face pure-PyTorch path (per-level grid_sample, stack, weighted sum)
import torch
import torch.nn.functional as F


def forward(value, spatial_shapes, sampling_locations, attention_weights):
    N, _, H, D = value.shape
    _, Lq, _, L, P, _ = sampling_locations.shape
    value_list = value.split([h * w for h, w in spatial_shapes], dim=1)
    grids = 2 * sampling_locations - 1
    sampled = []
    for lvl, (h, w) in enumerate(spatial_shapes):
        v = value_list[lvl].flatten(2).transpose(1, 2).reshape(N * H, D, h, w)
        g = grids[:, :, :, lvl].transpose(1, 2).flatten(0, 1)
        sampled.append(F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False))
    aw = attention_weights.transpose(1, 2).reshape(N * H, 1, Lq, L * P)
    out = (torch.stack(sampled, dim=-2).flatten(-2) * aw).sum(-1).view(N, H * D, Lq)
    return out.transpose(1, 2).contiguous()
'''

GDINO_LEVELS = ((100, 167), (50, 84), (25, 42), (13, 21))   # Grounding DINO tiny, 800x1333 image
M2F_LEVELS = ((25, 42), (50, 84), (100, 168))               # Mask2Former Swin-T pixel decoder, 800x1344

PROBLEM = Problem(
    name="msdeform_attn",
    title="Multi-scale deformable attention sampling (Deformable DETR / Grounding DINO / Mask2Former)",
    description=(
        "For every (batch n, query q, head h): out[n, q, h*D:(h+1)*D] = sum over levels l and points p of "
        "attention_weights[n,q,h,l,p] * bilinear_sample(value level l, head h, sampling_locations[n,q,h,l,p]). "
        "Bilinear sampling follows F.grid_sample(align_corners=False, padding_mode='zeros'). fp32. In Hugging Face "
        "transformers this runs as a per-level grid_sample loop in pure PyTorch; the best known implementation is "
        "the Deformable DETR authors' CUDA kernel, and the score is the speedup over it."
    ),
    reference=reference,
    make_inputs=make_inputs,
    seed_src=SEED_SRC,
    shapes_dev=[
        {"N": 1, "Lq": 0, "H": 8, "D": 32, "P": 4, "levels": GDINO_LEVELS},     # Grounding DINO encoder, x6 per forward
        {"N": 1, "Lq": 0, "H": 8, "D": 32, "P": 4, "levels": M2F_LEVELS},       # Mask2Former pixel decoder, x6
        {"N": 1, "Lq": 900, "H": 8, "D": 32, "P": 4, "levels": GDINO_LEVELS},   # Grounding DINO decoder, x6
    ],
    shapes_heldout=[
        {"N": 2, "Lq": 777, "H": 8, "D": 32, "P": 4, "levels": ((37, 53), (19, 27), (10, 14))},
        {"N": 1, "Lq": 0, "H": 4, "D": 64, "P": 8, "levels": ((48, 64),)},
        {"N": 3, "Lq": 50, "H": 2, "D": 16, "P": 1, "levels": ((7, 9), (4, 5))},
        {"N": 1, "Lq": 1000, "H": 8, "D": 32, "P": 4, "levels": ((31, 45), (16, 23), (8, 12), (4, 6), (1, 1))},
        {"N": 4, "Lq": 0, "H": 8, "D": 32, "P": 4, "levels": ((40, 40), (20, 20), (10, 10), (5, 5))},
        {"N": 1, "Lq": 333, "H": 6, "D": 24, "P": 3, "levels": ((20, 31), (9, 17))},   # D not a power of two
    ],
    small_dev=[{"N": 1, "Lq": 0, "H": 2, "D": 8, "P": 2, "levels": ((6, 7), (3, 4))}],
    small_heldout=[{"N": 2, "Lq": 5, "H": 3, "D": 4, "P": 1, "levels": ((5, 3),)}],
    dtype_cuda="float32",
    dists=("normal", "wide", "edge"),
    runtime_share=0.29,  # core function share of a Grounding DINO tiny / Mask2Former Swin-T forward (HF, H100, eager)
    notes="score = speedup vs ddetr_cuda (sum over dev shapes)",
    tol=(5e-4, 5e-4, 1e-5),
    bytes_moved=bytes_moved,
    extra_baselines={"ddetr_cuda": _ddetr_cuda_kernel, "compile_max_autotune": _compile_max_autotune},
    score_baseline="ddetr_cuda",
)
