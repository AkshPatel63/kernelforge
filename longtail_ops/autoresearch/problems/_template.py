"""TEMPLATE for a new research target. Copy to <your_problem>.py (no leading underscore) and fill in.

How to pick the target: profile the real model first (torch.profiler, top ops by CUDA time), take the
hot chain of small memory-bound ops, and put the exact PyTorch code of that chain into `reference`.
Then set `runtime_share` to the measured share of end-to-end runtime so the report can project
real savings instead of guessing.

Rules of thumb:
  * `reference` must be self-contained (no helpers defined elsewhere) because its source is shown
    to the LLM verbatim.
  * `shapes_dev` should be the shapes your real workload uses. `shapes_heldout` must be DIFFERENT,
    include sizes that are not multiples of 2/16/128, and are never shown to the agent.
  * Compute in fp32 inside the reference and cast at the end, like the real model does.
"""
import torch

from .base import Problem, rand


def reference(a, b):
    # TODO: replace with the exact op chain from your model
    return (a * b).float().softmax(-1).to(a.dtype)


def make_inputs(shape, gen, device, dtype, dist):
    # TODO: build inputs with the same layout/dtypes the real model feeds this op
    return rand((shape["B"], shape["D"]), gen, device, dtype, dist), rand((shape["B"], shape["D"]), gen, device, dtype, dist)


SEED_SRC = '''\
# IDEA: baseline, plain PyTorch ops
import torch


def forward(a, b):
    return (a * b).float().softmax(-1).to(a.dtype)
'''

PROBLEM = Problem(
    name="_template",
    title="TODO",
    description="TODO: one paragraph on what this op is and why it is slow in eager mode.",
    reference=reference,
    make_inputs=make_inputs,
    seed_src=SEED_SRC,
    shapes_dev=[{"B": 4096, "D": 4096}],
    shapes_heldout=[{"B": 1001, "D": 3000}],
    small_dev=[{"B": 8, "D": 256}],
    small_heldout=[{"B": 5, "D": 300}],
    runtime_share=None,  # TODO: measured share of the real model's runtime (0..1)
)
