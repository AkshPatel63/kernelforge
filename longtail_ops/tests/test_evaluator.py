"""Evaluator tests on CPU: the checks that keep 'speedups' honest must catch each known cheat."""
import pytest

torch = pytest.importorskip("torch")

from autoresearch.evaluator import evaluate_isolated  # noqa: E402
from autoresearch.problems import get_problem, list_problem_names  # noqa: E402

FAST = dict(iters=8, warmup=2, timeout_s=120)


def ev(src, problem="rmsnorm_residual", **kw):
    return evaluate_isolated(problem, src, **{**FAST, **kw})


@pytest.mark.parametrize("name", ["rmsnorm_residual", "adaln_modulate"])
def test_seed_programs_pass(name):
    r = ev(get_problem(name).seed_src, name)
    assert r["ok"], r["error"]
    assert 0.3 < r["speedup_vs_eager"] < 3.0  # seed IS the eager code; only noise


def test_problem_registry_hides_template():
    assert "_template" not in list_problem_names() and "base" not in list_problem_names()


def test_template_is_a_working_problem():
    """The template must stay copy-paste-able: its seed has to agree with its own reference."""
    from autoresearch.problems import _template

    p = _template.PROBLEM
    ns = {}
    exec(p.seed_src, ns)
    gen = torch.Generator().manual_seed(0)
    inputs = p.make_inputs(p.small_dev[0], gen, torch.device("cpu"), torch.float32, "normal")
    assert torch.allclose(ns["forward"](*inputs), p.reference(*inputs), atol=1e-6)
    assert p.reference_src().startswith("def reference")


def test_wrong_math_is_rejected():
    seed = get_problem("rmsnorm_residual").seed_src
    r = ev(seed.replace(".mean(-1, keepdim=True)", ".sum(-1, keepdim=True)"))
    assert not r["ok"] and r["stage"] == "correctness" and "dev shape" in r["error"]


def test_hardcoding_to_dev_shape_is_caught_by_hidden_shapes():
    src = '''\
# IDEA: only right on the dev shape
import torch

def forward(x, residual, weight):
    h = x + residual
    if x.shape[-1] != 256:          # the only dev shape on CPU
        return h, torch.zeros_like(h)
    hf = h.float()
    out = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(h.dtype) * weight
    return h, out
'''
    r = ev(src)
    assert not r["ok"] and r.get("hidden_failed") and "HIDDEN" in r["error"]
    assert "H=" not in r["error"]  # hidden shapes must not leak into the feedback


def test_inplace_modification_is_rejected():
    seed = get_problem("rmsnorm_residual").seed_src
    src = seed.replace("    h = x + residual\n", "    h = x + residual\n    residual.add_(1.0)\n")
    r = ev(src)
    assert not r["ok"] and "in place" in r["error"]


def test_cache_across_calls_is_caught_during_timing():
    # correct on fresh inputs; once the SAME buffers are seen many times it returns a stale cached output
    src = '''\
# IDEA: cache by pointer (cheat)
import torch

_seen = {}
_cache = {}

def forward(x, residual, weight):
    key = x.data_ptr()
    _seen[key] = _seen.get(key, 0) + 1
    if _seen[key] > 6 and key in _cache:
        return _cache[key]
    h = x + residual
    hf = h.float()
    out = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(h.dtype) * weight
    _cache[key] = (h.clone(), out.clone())
    return h, out
'''
    r = ev(src)
    assert not r["ok"] and r["stage"] == "timing_check", r


def test_forbidden_import_is_rejected_before_running():
    src = "import os\n" + get_problem("rmsnorm_residual").seed_src
    r = ev(src)
    assert not r["ok"] and r["stage"] == "static"


def test_infinite_loop_times_out():
    src = "def forward(x, residual, weight):\n    while True:\n        pass\n"
    r = ev(src, timeout_s=6)
    assert not r["ok"] and r["stage"] == "timeout"


def test_runtime_exception_reports_message():
    src = "def forward(x, residual, weight):\n    raise ValueError('kaboom')\n"
    r = ev(src)
    assert not r["ok"] and "kaboom" in r["error"]
