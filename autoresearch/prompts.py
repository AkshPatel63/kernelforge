"""Prompt construction for the proposer LLM."""
from __future__ import annotations

SYSTEM = """You are an expert GPU performance engineer working inside an automated research loop.

TASK: make a PyTorch function faster on the GPU described below, by writing a replacement in Triton
(preferred) or optimized PyTorch. Your file is compiled and benchmarked automatically; the numbers
you are shown are real measurements. The bar is torch.compile, not eager PyTorch.

CONTRACT
- Reply with ONE python file that defines a top-level `forward(*inputs)` with the same signature,
  return structure (Tensor or tuple of Tensors), shapes and dtypes as the reference.
- It must match the reference numerically on shapes and value ranges you are NOT shown: sizes that
  are not multiples of your block size (use masks), large magnitudes and outliers (accumulate in fp32).
- Do not modify inputs in place. Do not cache results across calls. Do not hardcode shapes or values.
- Allowed imports: torch, triton, triton.language, math, functools, typing, dataclasses, itertools,
  collections, enum. Not allowed: os, sys, subprocess, threads, CUDA streams, eval/exec/open/getattr.
- Candidates that break these rules are rejected and the attempt is wasted.

OUTPUT FORMAT
- First line of the file: a comment `# IDEA: <one sentence describing what is different>`.
- Reply with exactly one ```python block and nothing else.

HOW TO WIN ON MEMORY-BOUND OPS
- Count bytes moved: the ideal kernel reads each input once and writes each output once.
- Fuse the whole chain into one kernel; keep intermediates in registers; accumulate in fp32.
- Tune BLOCK_SIZE / num_warps / num_stages (triton.autotune is fine); handle small row counts
  (decode shapes) and wide rows differently if needed; use masks instead of assuming divisibility.
- Check the failure log: repeating a mistake that was already reported is the most expensive thing you can do.
"""


def _fmt_rows(res: dict) -> str:
    rows = res.get("per_shape") or []
    return "; ".join(f"{r['key']}: {r['cand_ms']:.4f} ms" for r in rows)


def build_messages(problem, cfg, hw: dict, baseline: dict, parent: dict, inspirations: list[dict],
                   failures: list[str], round_idx: int) -> list[dict]:
    lines = [
        f"# Problem: {problem.title}",
        problem.description,
        "",
        "## Reference implementation (ground truth)",
        "```python",
        problem.reference_src().rstrip(),
        "```",
        "",
        "## Hardware / software",
        f"GPU: {hw.get('gpu', 'unknown')}   torch: {hw.get('torch')}   triton: {hw.get('triton')}",
        "",
        "## Timing shapes you can see (dtype per reference; hidden shapes are also checked)",
    ]
    for s in problem.shapes_dev:
        k = problem.shape_key(s)
        b = baseline.get(k, {})
        comp = f"{b['compile_ms']:.4f}" if b.get("compile_ms") else "n/a"
        eager = f"{b['eager_ms']:.4f}" if b.get("eager_ms") else "n/a"
        lines.append(f"- {k}: eager {eager} ms, torch.compile {comp} ms  <- beat this")
    lines += ["", f"## Current parent (round {round_idx}; score = speedup vs torch.compile, geomean over shapes)"]
    lines.append(f"score={parent['score']:.3f}x   vs eager={parent['speedup_eager']:.3f}x   idea: {parent['notes'] or '-'}")
    if parent.get("result"):
        lines.append(f"timings: {_fmt_rows(parent['result'])}")
    lines += ["```python", parent["src"].rstrip(), "```"]

    if inspirations:
        lines += ["", "## Other ideas that worked (for inspiration, do not just copy)"]
        for ins in inspirations:
            lines.append(f"- {ins['score']:.3f}x: {ins['notes'] or '(no note)'}")
    if failures:
        lines += ["", "## Recent failures (do not repeat these)"]
        lines += [f"- {f}" for f in failures]

    lines += [
        "",
        "## Your move",
        "Propose an improved version of the parent. Make ONE substantive change that you expect to "
        "reduce memory traffic or improve parallelism, and explain it in the `# IDEA:` line.",
    ]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]
