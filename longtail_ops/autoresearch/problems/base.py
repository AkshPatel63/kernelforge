"""The Problem interface: what a research target has to provide."""
from __future__ import annotations

import inspect
import textwrap
from dataclasses import dataclass, field
from typing import Callable, Optional


def rand(shape, gen, device, dtype, dist: str = "normal"):
    """Random tensor with a selectable value distribution.

    The evaluator checks every candidate on several distributions so that kernels cannot get away
    with tuning for 'nice' N(0,1) data (overflow, missing fp32 accumulation, outlier handling).
    """
    import torch

    x = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
    if dist == "large":
        x = x * 30.0
    elif dist == "tiny":
        x = x * 1e-3
    elif dist == "outlier":
        mask = torch.rand(shape, generator=gen, device=device) < 1e-3
        x = torch.where(mask, x * 200.0, x)
    elif dist != "normal":
        raise ValueError(dist)
    return x.to(dtype)


# (rtol, atol, relative-L2) by dtype name
DEFAULT_TOLERANCES = {
    "bfloat16": (3e-2, 3e-2, 1.5e-2),
    "float16": (1e-2, 1e-2, 5e-3),
    "float32": (1e-4, 1e-4, 1e-5),
}


@dataclass
class Problem:
    name: str
    title: str
    description: str                    # what the op is and where it shows up in real models
    reference: Callable                 # (*inputs) -> Tensor | tuple[Tensor]; the ground truth
    make_inputs: Callable               # (shape: dict, gen, device, dtype, dist) -> tuple
    seed_src: str                       # starting candidate: a plain-PyTorch `forward`
    shapes_dev: list[dict]              # shown to the agent, used for timing
    shapes_heldout: list[dict]          # hidden from the agent, correctness only
    small_dev: list[dict]               # tiny versions for CPU smoke tests
    small_heldout: list[dict]
    dtype_cuda: str = "bfloat16"
    dists: tuple = ("normal", "large", "outlier")
    allow_inplace: bool = False
    # Share of end-to-end runtime this op takes in the real model (0..1). Measure it with the
    # profiler during triage; None means "unknown", and the report will say so.
    runtime_share: Optional[float] = None
    notes: str = ""
    # Optional extras ----------------------------------------------------------------------------
    tol: Optional[tuple] = None              # (rtol, atol, rel_l2) override of DEFAULT_TOLERANCES
    bytes_moved: Optional[Callable] = None   # shape -> minimum DRAM bytes (for % of bandwidth roofline)
    # name -> zero-arg factory returning a callable(*inputs); timed like the candidate (e.g. a vendor kernel)
    extra_baselines: dict = field(default_factory=dict)
    score_baseline: str = "compile"          # what combined_score is relative to: "compile", "eager" or an extra baseline

    # --- helpers used by the evaluator -------------------------------------------------------
    def reference_src(self) -> str:
        return textwrap.dedent(inspect.getsource(self.reference))

    def dtype_name(self, device_type: str) -> str:
        return self.dtype_cuda if device_type == "cuda" else "float32"

    def dev_shapes(self, device_type: str) -> list[dict]:
        return self.shapes_dev if device_type == "cuda" else self.small_dev

    def hidden_shapes(self, device_type: str) -> list[dict]:
        return self.shapes_heldout if device_type == "cuda" else self.small_heldout

    def tolerances(self, dtype_name: str):
        return self.tol if self.tol is not None else DEFAULT_TOLERANCES[dtype_name]

    @staticmethod
    def shape_key(shape: dict) -> str:
        return ",".join(f"{k}={v}" for k, v in shape.items())
