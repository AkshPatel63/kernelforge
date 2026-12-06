"""End-to-end loop test with a scripted 'LLM' and the local backend (CPU)."""
import json

import pytest

pytest.importorskip("torch")

from autoresearch.backends import LocalBackend  # noqa: E402
from autoresearch.config import RunConfig  # noqa: E402
from autoresearch.loop import ResearchLoop, extract_code, extract_idea  # noqa: E402
from autoresearch.problems import get_problem  # noqa: E402

GOOD = '''\
# IDEA: fuse via rsqrt of mean in fp32 {n}
import torch

def forward(x, residual, weight):
    h = x + residual
    hf = h.float()
    out = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(h.dtype) * weight  # variant {n}
    return h, out
'''
BAD = '''\
# IDEA: drop the residual (wrong)
import torch

def forward(x, residual, weight):
    hf = x.float()
    return x, (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * weight
'''
FORBIDDEN = "# IDEA: peek\nimport os\n" + GOOD.split("\n", 1)[1].replace("{n}", "x")


class ScriptedLLM:
    def __init__(self):
        self.i = 0

    def chat(self, messages, temperature=0.8):
        assert messages[0]["role"] == "system" and "torch.compile" in messages[1]["content"]
        self.i += 1
        pick = self.i % 4
        code = {0: BAD, 1: GOOD.replace("{n}", str(self.i)), 2: FORBIDDEN, 3: GOOD.replace("{n}", str(self.i))}[pick]
        return f"Here you go:\n```python\n{code}```\n", {"in": 1000, "out": 400}

    def cost(self, usage):
        return (usage["in"] * 1.0 + usage["out"] * 3.0) / 1e6


def test_extractors():
    assert extract_code("x\n```python\na=1\n```\ny") == "a=1\n"
    assert extract_code("no code here") is None
    assert extract_idea("# IDEA: do the thing\nimport torch") == "do the thing"


def test_loop_runs_and_persists(tmp_path):
    cfg = RunConfig(problem="rmsnorm_residual", tag="t", owner="test", rounds=3, n_candidates=4,
                    iters=6, warmup=2, verify_iters=8, timeout_s=120, budget_usd=5, patience=5, eval_gpu="L4")
    logs = []
    loop = ResearchLoop(get_problem(cfg.problem), cfg, ScriptedLLM(), LocalBackend(workers=2), str(tmp_path),
                        on_round=lambda: logs.append("commit"), log=lambda m: logs.append(m))
    s = loop.run()

    assert s["status"] == "done" and s["rounds_done"] >= 1
    assert s["evals"]["total"] > 1 and s["evals"]["correct"] >= 2
    by = s["evals"]["by_stage"]
    assert by.get("correctness", 0) >= 1 and by.get("static", 0) >= 1  # BAD and FORBIDDEN were filtered
    assert s["costs"]["llm_usd"] > 0 and s["costs"]["gpu_usd"] >= 0
    assert s["best"]["correct"] and (tmp_path / "best.py").exists()
    assert s["verified"], "top candidates must be re-verified"
    assert len(s["curve"]) == s["rounds_done"]
    assert (tmp_path / "archive.jsonl").read_text().count("\n") == s["evals"]["total"]
    assert any(l == "commit" for l in logs)
    json.loads((tmp_path / "summary.json").read_text())


def test_seed_failure_is_reported(tmp_path):
    import dataclasses

    base = get_problem("rmsnorm_residual")
    broken = dataclasses.replace(base, seed_src="def forward(x, residual, weight):\n    return x\n")
    cfg = RunConfig(problem="rmsnorm_residual", rounds=1, n_candidates=1, iters=4, warmup=1)
    loop = ResearchLoop(broken, cfg, ScriptedLLM(), LocalBackend(), str(tmp_path), log=lambda m: None)
    with pytest.raises(RuntimeError):
        loop.run()
    assert json.loads((tmp_path / "summary.json").read_text())["status"] == "failed"
