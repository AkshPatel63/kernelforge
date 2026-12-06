"""Trusted evaluation harness for KernelForge. Runs inside the Modal GPU container.

Task: fused residual-add + RMSNorm, as in a Qwen3 decoder layer (hidden=1024, bf16).

Candidate contract: the code must define
    fused_add_rmsnorm(x, residual, weight, eps) -> (h, out)
where x, residual are [N, 1024] bf16 CUDA tensors, weight is [1024] bf16, and
    h   = x + residual                       (bf16, the new residual stream)
    out = weight * rmsnorm(h)                (bf16; statistics computed in fp32)

Every candidate goes through 3 gates, in order:
    1. compile  - code loads and runs
    2. correct  - matches a high-precision reference on many inputs, incl. held-out shapes;
                  must not modify its inputs and must not secretly call PyTorch compute ops
    3. timing   - median latency (triton do_bench: warm-up, CUDA events, L2 flush),
                  compared with baselines measured in the same container
"""
import importlib.util
import os
import re
import tempfile
import time
import traceback

import torch
from triton.testing import do_bench

HIDDEN = 1024
DTYPE = torch.bfloat16
EPS = 1e-6

CHECK_ROWS = [1, 7, 512, 4096, 16384]   # decode-like (1, 7) to prefill-like (16384)
HELDOUT_ROWS = [3, 1000, 8191]          # never shown to the agent
INPUT_CASES = [(0, 1.0), (1, 8.0)]      # (seed, scale): normal and large-magnitude inputs
TIMING_ROWS = [16, 4096]                # decode batch vs prefill

# A candidate may be at most TOL_FACTOR x as wrong as PyTorch eager itself (+ a small floor),
# measured against an fp32 reference. This adapts the tolerance to bf16 rounding.
TOL_FACTOR = 2.0
TOL_FLOOR = 1e-3

# PyTorch compute ops a candidate must not call (it should do the work in its own kernel).
# Allocation/view ops like empty_like, view, contiguous are allowed.
FORBIDDEN_ATEN = {
    "aten::add", "aten::add_", "aten::sub", "aten::mul", "aten::mul_", "aten::div",
    "aten::pow", "aten::square", "aten::mean", "aten::sum", "aten::var", "aten::rsqrt",
    "aten::sqrt", "aten::norm", "aten::linalg_vector_norm", "aten::rms_norm",
    "aten::_fused_rms_norm", "aten::layer_norm", "aten::native_layer_norm",
    "aten::_to_copy", "aten::copy_", "aten::mm", "aten::matmul", "aten::bmm",
}


# ---------------------------------------------------------------- references

def reference_eager(x, residual, weight, eps=EPS):
    """PyTorch eager: same math as Hugging Face Qwen3RMSNorm applied to (x + residual)."""
    h = x + residual
    hf = h.float()
    hf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    return h, weight * hf.to(h.dtype)


def golden(x, residual, weight, eps=EPS):
    """High-precision target: fp32 everywhere after the (model-defined) bf16 residual add."""
    h = (x + residual).float()
    out = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    return h, out


def make_inputs(rows, seed, scale):
    g = torch.Generator(device="cuda").manual_seed(seed * 100003 + rows)

    def rnd(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32)

    x = (rnd(rows, HIDDEN) * scale).to(DTYPE)
    residual = (rnd(rows, HIDDEN) * scale).to(DTYPE)
    weight = (1.0 + 0.1 * rnd(HIDDEN)).to(DTYPE)   # trained norm weights sit near 1
    return x, residual, weight


# ---------------------------------------------------------------- helpers

def _short_tb(limit=1500):
    return traceback.format_exc()[-limit:]


def _max_err(a, b):
    return (a.float() - b.float()).abs().max().item()


def load_candidate(code, name):
    """Write code to a real file and import it (Triton's JIT reads kernel source via inspect)."""
    safe = re.sub(r"\W", "_", name)
    path = os.path.join(tempfile.mkdtemp(), f"cand_{safe}.py")
    with open(path, "w") as f:
        f.write(code)
    spec = importlib.util.spec_from_file_location(f"cand_{safe}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "fused_add_rmsnorm", None)
    if not callable(fn):
        raise AttributeError("code does not define fused_add_rmsnorm(x, residual, weight, eps)")
    return fn


def bench(fn, rows):
    x, r, w = make_inputs(rows, seed=42, scale=1.0)
    p20, p50, p80 = do_bench(lambda: fn(x, r, w, EPS), warmup=25, rep=100, quantiles=[0.2, 0.5, 0.8])
    return {"median_us": round(p50 * 1e3, 2), "p20_us": round(p20 * 1e3, 2), "p80_us": round(p80 * 1e3, 2)}


# ---------------------------------------------------------------- gate 2: correctness

def check_correctness(fn):
    """Returns {"ok": bool, "reason": str|None, "max_err_out": float, "cases": [...]}."""
    cases = []
    for rows in CHECK_ROWS + HELDOUT_ROWS:
        for seed, scale in INPUT_CASES:
            x, r, w = make_inputs(rows, seed, scale)
            xs, rs, ws = x.clone(), r.clone(), w.clone()
            res = fn(x, r, w, EPS)
            torch.cuda.synchronize()

            if not (isinstance(res, (tuple, list)) and len(res) == 2):
                return {"ok": False, "reason": "must return a tuple (h, out)", "cases": cases}
            h, out = res
            for name, t in (("h", h), ("out", out)):
                if not torch.is_tensor(t) or t.shape != x.shape or t.dtype != DTYPE or not t.is_cuda:
                    got = (tuple(t.shape), t.dtype) if torch.is_tensor(t) else type(t).__name__
                    return {"ok": False, "reason": f"{name} has wrong shape/dtype/device: {got}", "cases": cases}
            if not (torch.equal(x, xs) and torch.equal(r, rs) and torch.equal(w, ws)):
                return {"ok": False, "reason": "candidate modified its input tensors", "cases": cases}

            gh, gout = golden(xs, rs, ws)
            eh, eout = reference_eager(xs, rs, ws)
            err_h, err_out = _max_err(h, gh), _max_err(out, gout)
            tol_h = TOL_FACTOR * _max_err(eh, gh) + TOL_FLOOR
            tol_out = TOL_FACTOR * _max_err(eout, gout) + TOL_FLOOR
            ok = err_h <= tol_h and err_out <= tol_out   # NaN compares False -> fails
            cases.append({
                "rows": rows, "seed": seed, "scale": scale, "heldout": rows in HELDOUT_ROWS,
                "err_h": err_h, "err_out": err_out, "tol_out": round(tol_out, 5), "ok": ok,
            })

    bad = [c for c in cases if not c["ok"]]
    max_err_out = max(c["err_out"] for c in cases)
    if bad:
        c = bad[0]
        reason = (f"{len(bad)}/{len(cases)} cases wrong; e.g. rows={c['rows']} scale={c['scale']}: "
                  f"err_out={c['err_out']:.4g} (tol {c['tol_out']:.4g}), err_h={c['err_h']:.4g}")
        return {"ok": False, "reason": reason, "max_err_out": max_err_out, "cases": cases}
    return {"ok": True, "reason": None, "max_err_out": max_err_out, "cases": cases}


def forbidden_torch_ops(fn):
    """Run once under the profiler and list any PyTorch compute ops the candidate called."""
    x, r, w = make_inputs(512, 0, 1.0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        fn(x, r, w, EPS)
        torch.cuda.synchronize()
    return sorted({e.name for e in prof.events()} & FORBIDDEN_ATEN)


# ---------------------------------------------------------------- baselines

_BASELINES = None


def _liger_impl():
    """Liger-Kernel's Triton RMSNorm (llama casting mode = Qwen3 semantics), after an eager add."""
    from liger_kernel.transformers.rms_norm import LigerRMSNorm

    mod = LigerRMSNorm(HIDDEN, eps=EPS, casting_mode="llama").cuda().to(DTYPE)

    @torch.no_grad()
    def fn(x, residual, weight, eps=EPS):
        mod.weight.data = weight
        h = x + residual
        return h, mod(h)

    return fn


def baselines():
    """Measure eager, torch.compile and Liger once per container (cached)."""
    global _BASELINES
    if _BASELINES is not None:
        return _BASELINES

    try:  # allow one compiled graph per tested shape
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.recompile_limit = 64
    except Exception:
        pass

    impls = {"eager": lambda: reference_eager,
             "torch_compile": lambda: torch.compile(reference_eager, dynamic=False),
             "liger": _liger_impl}
    result = {}
    for name, make in impls.items():
        t0 = time.time()
        try:
            fn = make()
            corr = check_correctness(fn)
            result[name] = {
                "correct": corr["ok"], "max_err_out": corr.get("max_err_out"),
                "timing": {str(r): bench(fn, r) for r in TIMING_ROWS},
                "setup_s": round(time.time() - t0, 1),
            }
        except Exception:
            result[name] = {"error": _short_tb(800)}
    _BASELINES = result
    return result


# ---------------------------------------------------------------- main entry

def evaluate(code, candidate_id="candidate"):
    t0 = time.time()
    rec = {"candidate_id": candidate_id, "gpu": torch.cuda.get_device_name(),
           "status": None, "error": None, "max_err_out": None, "timing": None,
           "baselines": None, "speedup": None}

    # Gate 1a: load the code
    try:
        fn = load_candidate(code, candidate_id)
    except Exception:
        rec.update(status="compile_error", error=_short_tb())
        return _finish(rec, t0)

    # Gate 1b + 2: first calls compile the Triton kernel, then check correctness
    try:
        corr = check_correctness(fn)
    except Exception as e:
        is_compile = "triton" in type(e).__module__ or "Compilation" in type(e).__name__
        rec.update(status="compile_error" if is_compile else "runtime_error", error=_short_tb())
        return _finish(rec, t0)
    rec["max_err_out"] = corr.get("max_err_out")
    rec["correctness_cases"] = corr["cases"]
    if not corr["ok"]:
        rec.update(status="incorrect", error=corr["reason"])
        return _finish(rec, t0)

    cheats = forbidden_torch_ops(fn)
    if cheats:
        rec.update(status="cheating", error=f"calls PyTorch compute ops instead of its own kernel: {cheats}")
        return _finish(rec, t0)

    # Gate 3: timing, against baselines measured in this same container
    rec["timing"] = {str(r): bench(fn, r) for r in TIMING_ROWS}
    rec["baselines"] = baselines()
    rec["speedup"] = {
        name: {r: round(b["timing"][r]["median_us"] / rec["timing"][r]["median_us"], 3) for r in rec["timing"]}
        for name, b in rec["baselines"].items() if "timing" in b
    }
    rec["status"] = "ok"
    return _finish(rec, t0)


def _finish(rec, t0):
    rec["eval_seconds"] = round(time.time() - t0, 1)
    return rec


# ---------------------------------------------------------------- finalist re-check

def compare(candidates, reps=5, seed=0):
    """Time several kernels + baselines side by side on THIS GPU, in shuffled order, `reps` times.

    candidates: list of (candidate_id, code). Each is re-checked for correctness first.
    Returns per-implementation median-of-medians and min/max across reps, per size.
    """
    import random

    t0 = time.time()
    impls = {"eager": reference_eager}
    try:
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.recompile_limit = 64
    except Exception:
        pass
    impls["torch_compile"] = torch.compile(reference_eager, dynamic=False)
    rejected = {}
    for cid, code in candidates:
        try:
            fn = load_candidate(code, cid)
            corr = check_correctness(fn)
            if not corr["ok"]:
                rejected[cid] = corr["reason"]
                continue
            impls[cid] = fn
        except Exception:
            rejected[cid] = _short_tb(300)

    samples = {name: {str(r): [] for r in TIMING_ROWS} for name in impls}
    rng = random.Random(seed)
    for _ in range(reps):
        order = list(impls)
        rng.shuffle(order)          # no implementation always runs first/last
        for name in order:
            for r in TIMING_ROWS:
                samples[name][str(r)].append(bench(impls[name], r)["median_us"])

    def summarize(xs):
        xs = sorted(xs)
        return {"median_us": round(xs[len(xs) // 2], 2), "min_us": xs[0], "max_us": xs[-1], "all_us": xs}

    stats = {name: {r: summarize(v) for r, v in per.items()} for name, per in samples.items()}
    speedup_vs_compile = {
        name: {r: round(stats["torch_compile"][r]["median_us"] / s[r]["median_us"], 3) for r in s}
        for name, s in stats.items()
    }
    return {"gpu": torch.cuda.get_device_name(), "reps": reps, "stats": stats,
            "speedup_vs_compile": speedup_vs_compile, "rejected": rejected,
            "seconds": round(time.time() - t0, 1)}
