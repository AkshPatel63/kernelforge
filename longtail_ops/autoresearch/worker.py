"""Evaluates ONE candidate in a fresh process: static guard -> import -> correctness -> timing.

Run as:  python -m autoresearch.worker --problem NAME --candidate FILE --out FILE.json

Why a separate process: a bad kernel can hang or corrupt the CUDA context (illegal memory access).
The parent (evaluator.py) enforces a timeout and reads the JSON this script writes.

Anti-cheating measures implemented here (each one exists because LLM kernel agents have been
caught doing the thing it prevents):
  * correctness is checked on dev shapes AND hidden shapes, on three value distributions, with
    fresh random seeds on every evaluation (no hardcoding, no caching by shape);
  * inputs are cloned per call and compared afterwards (no in-place tricks), outputs must not alias inputs;
  * during timing the inputs are refreshed IN PLACE from a pool before every call, and the last
    timed output is re-verified against the reference (a cache keyed on pointer/version would be exposed);
  * the L2 cache is flushed before every timed call (repeated runs on the same buffer otherwise
    flatter memory-bound kernels, for the baselines as much as for the candidate);
  * eager and torch.compile baselines are timed with the exact same harness as the candidate.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import secrets
import statistics
import sys
import time
import traceback
from pathlib import Path

K_POOL = 3


def _tail(s: str, n: int = 2500) -> str:
    return s if len(s) <= n else "..." + s[-n:]


def _clone(inputs):
    import torch

    return tuple(t.clone() if torch.is_tensor(t) else t for t in inputs)


def _build(problem, shape, seed, dist, device, dtype):
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    return tuple(problem.make_inputs(shape, gen, device, dtype, dist))


def _flat(out):
    import torch

    if torch.is_tensor(out):
        return [out]
    if isinstance(out, (tuple, list)) and all(torch.is_tensor(o) for o in out):
        return list(out)
    raise TypeError(f"forward must return a Tensor or a tuple of Tensors, got {type(out).__name__}")


def _compare(cand, ref, rtol, atol, rel_l2):
    import torch

    c, r = _flat(cand), _flat(ref)
    if len(c) != len(r):
        return False, f"returned {len(c)} tensors, expected {len(r)}"
    for i, (a, b) in enumerate(zip(c, r)):
        if a.shape != b.shape:
            return False, f"output {i}: shape {tuple(a.shape)} != expected {tuple(b.shape)}"
        if a.dtype != b.dtype:
            return False, f"output {i}: dtype {a.dtype} != expected {b.dtype}"
        if a.device != b.device:
            return False, f"output {i}: device {a.device} != expected {b.device}"
        af, bf = a.float(), b.float()
        if torch.isfinite(bf).all() and not torch.isfinite(af).all():
            return False, f"output {i}: contains NaN/Inf but the reference is finite"
        err = (af - bf).abs()
        bad = err > (atol + rtol * bf.abs())
        l2 = (err.pow(2).sum().sqrt() / (bf.pow(2).sum().sqrt() + 1e-12)).item()
        if bool(bad.any()) or l2 > rel_l2:
            return False, (
                f"output {i}: max_abs_err={err.max().item():.4g}, "
                f"mismatched_elements={bad.float().mean().item():.2%}, rel_l2={l2:.3g}"
            )
    return True, ""


def _check_case(problem, fn, shape, seed, dist, device, dtype, tol):
    import torch

    inputs = _build(problem, shape, seed, dist, device, dtype)
    inputs_c, inputs_r = _clone(inputs), _clone(inputs)
    out_c = fn(*inputs_c)
    if device.type == "cuda":
        torch.cuda.synchronize()
    out_r = problem.reference(*inputs_r)
    ok, msg = _compare(out_c, out_r, *tol)
    if not ok:
        return False, msg
    if not problem.allow_inplace:
        for a, b in zip(inputs_c, inputs):
            if torch.is_tensor(a) and not torch.equal(a, b):
                return False, "an input tensor was modified in place"
    in_ptrs = {t.data_ptr() for t in inputs_c if torch.is_tensor(t) and t.numel() > 0}
    for o in _flat(out_c):
        if o.numel() > 0 and o.data_ptr() in in_ptrs:
            return False, "an output aliases an input tensor"
    return True, ""


def _time_fn(fn, live, pool, warmup, iters, device):
    """Median ms per call. Refreshes `live` in place from `pool` before every call and flushes L2."""
    import torch

    K = len(pool)
    cuda = device.type == "cuda"

    def refresh(i):
        for dst, src in zip(live, pool[i % K]):
            if torch.is_tensor(dst):
                dst.copy_(src)

    flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=device) if cuda else None
    out = None
    for i in range(warmup):
        refresh(i)
        out = fn(*live)
    if cuda:
        torch.cuda.synchronize()

    times, starts, ends = [], [], []
    for i in range(iters):
        refresh(warmup + i)
        if cuda:
            flush.zero_()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            out = fn(*live)
            e.record()
            starts.append(s)
            ends.append(e)
        else:
            t0 = time.perf_counter()
            out = fn(*live)
            times.append((time.perf_counter() - t0) * 1e3)
    if cuda:
        torch.cuda.synchronize()
        times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    last_idx = (warmup + iters - 1) % K
    return statistics.median(times), out, last_idx


PEAK_GBPS = {"H100": 3350, "H200": 4800, "B200": 8000, "A100": 2039, "L40S": 864, "A10": 600, "L4": 300, "T4": 320}


def _peak_gbps(gpu_name: str):
    for k, v in PEAK_GBPS.items():
        if k in gpu_name:
            return v
    return None


def _geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def _load_candidate(path: str):
    spec = importlib.util.spec_from_file_location("candidate_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["candidate_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def run(args) -> dict:
    import torch

    from autoresearch import guard
    from autoresearch.problems import get_problem

    t_start = time.time()
    res: dict = {"ok": False, "stage": "start", "error": ""}
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        res["device"] = device.type
        if device.type == "cuda":
            res["gpu"] = torch.cuda.get_device_name(0)
        res["torch"] = torch.__version__
        try:
            import triton

            res["triton"] = triton.__version__
        except Exception:
            res["triton"] = None

        problem = get_problem(args.problem)
        dtype = getattr(torch, problem.dtype_name(device.type))
        tol = problem.tolerances(problem.dtype_name(device.type))
        src = Path(args.candidate).read_text()

        # 1) static guard
        res["stage"] = "static"
        violations = guard.check_source(src)
        if violations:
            res["error"] = "Rejected by static checks: " + "; ".join(violations)
            return res

        # 2) import
        res["stage"] = "import"
        fn = _load_candidate(args.candidate).forward

        # 3) correctness: dev shapes, then hidden shapes
        res["stage"] = "correctness"
        t_first = None
        for label in ("dev", "hidden"):
            shapes = problem.dev_shapes(device.type) if label == "dev" else problem.hidden_shapes(device.type)
            for shape in shapes:
                for dist in problem.dists:
                    seed = secrets.randbits(62)
                    t0 = time.time()
                    try:
                        ok, msg = _check_case(problem, fn, shape, seed, dist, device, dtype, tol)
                    except Exception as e:  # compile errors, CUDA errors, wrong return type, ...
                        ok, msg = False, f"{type(e).__name__}: {_tail(str(e), 900)}"
                    if t_first is None:
                        t_first = time.time() - t0
                    if not ok:
                        if label == "dev":
                            res["error"] = f"Incorrect on dev shape {problem.shape_key(shape)} (dist={dist}): {msg}"
                        else:
                            res["hidden_failed"] = True
                            res["error"] = (
                                "FAILED HIDDEN CHECKS (shapes / value ranges you were not shown): "
                                f"{msg}. Typical causes: sizes not divisible by the block size, missing masks, "
                                "overflow on large inputs, accumulating in low precision, assuming N(0,1) data."
                            )
                        return res
        res["first_call_s"] = round(t_first or 0.0, 3)

        # 4) timing on dev shapes (+ re-verification of the last timed output)
        res["stage"] = "timing"
        per_shape = []
        extras = {}
        if args.baselines:
            wanted = None if args.baselines == "all" else set(args.baselines.split(","))
            for name, factory in problem.extra_baselines.items():
                if wanted is not None and name not in wanted:
                    continue
                try:
                    extras[name] = factory()
                except Exception as e:
                    res.setdefault("baseline_errors", {})[name] = _tail(f"{type(e).__name__}: {e}", 400)
        peak = _peak_gbps(res.get("gpu", ""))
        for shape in problem.dev_shapes(device.type):
            key = problem.shape_key(shape)
            pool = [
                _build(problem, shape, secrets.randbits(62), "normal", device, dtype) for _ in range(K_POOL)
            ]
            row = {"key": key}
            row["eager_ms"], _, _ = _time_fn(problem.reference, _clone(pool[0]), pool, args.warmup, args.iters, device)
            cand_ms, out, last = _time_fn(fn, _clone(pool[0]), pool, args.warmup, args.iters, device)
            row["cand_ms"] = cand_ms
            ok, msg = _compare(out, problem.reference(*pool[last]), *tol)
            if not ok:
                res["stage"] = "timing_check"
                res["error"] = (
                    "Output was wrong when the same input buffers were refreshed in place between calls "
                    f"(do not cache results across calls): {msg}"
                )
                return res
            row["compile_ms"] = None
            if args.measure_compile:
                try:
                    import torch._dynamo

                    torch._dynamo.reset()
                    compiled = torch.compile(problem.reference, dynamic=False, mode=args.compile_mode)
                    row["compile_ms"], _, _ = _time_fn(
                        compiled, _clone(pool[0]), pool, max(args.warmup, 5), args.iters, device
                    )
                except Exception as e:
                    row["compile_error"] = _tail(f"{type(e).__name__}: {e}", 400)
            for name, bfn in extras.items():
                try:
                    ms, bout, blast = _time_fn(bfn, _clone(pool[0]), pool, args.warmup, args.iters, device)
                    row[f"{name}_ms"] = ms
                    okb, msgb = _compare(bout, problem.reference(*pool[blast]), *tol)
                    if not okb:
                        row[f"{name}_mismatch"] = msgb
                except Exception as e:
                    row[f"{name}_error"] = _tail(f"{type(e).__name__}: {e}", 300)
            if problem.bytes_moved is not None and peak and device.type == "cuda":
                row["cand_pct_bw"] = round(100 * problem.bytes_moved(shape) / (cand_ms * 1e-3) / (peak * 1e9), 1)
            per_shape.append(row)

        res["per_shape"] = per_shape
        res["speedup_vs_eager"] = _geomean([r["eager_ms"] / r["cand_ms"] for r in per_shape])
        comp = [r["compile_ms"] / r["cand_ms"] for r in per_shape if r.get("compile_ms")]
        res["speedup_vs_compile"] = _geomean(comp) if len(comp) == len(per_shape) else None
        # total-time speedups (sum over dev shapes = what a model running all of them sees)
        cand_total = sum(r["cand_ms"] for r in per_shape)
        res["cand_total_ms"] = cand_total
        for key in ["eager", "compile"] + list(extras):
            vals = [r.get(f"{key}_ms") for r in per_shape]
            if all(v for v in vals):
                res[f"{key}_total_ms"] = sum(vals)
                res[f"total_speedup_vs_{key}"] = sum(vals) / cand_total
        res.update(ok=True, stage="done", error="")
        return res
    except Exception as e:
        res["error"] = _tail(f"{type(e).__name__}: {e}\n{traceback.format_exc()}", 2500)
        return res
    finally:
        res["wall_s"] = round(time.time() - t_start, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--measure-compile", action="store_true")
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--baselines", default="", help="comma list of problem.extra_baselines to time, or 'all'")
    args = ap.parse_args()
    result = run(args)
    Path(args.out).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
