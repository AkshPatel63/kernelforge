"""Where candidate evaluations run: locally (tests, CPU smoke runs) or fanned out over Modal GPUs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor


class LocalBackend:
    """Runs jobs in subprocesses on this machine. Used by the tests and for CPU smoke runs."""

    def __init__(self, workers: int = 1):
        self.workers = workers

    def run(self, jobs: list[dict]) -> list[dict]:
        from autoresearch.evaluator import evaluate_isolated

        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda j: evaluate_isolated(**j), jobs))


class ModalBackend:
    """Fans jobs out over Modal containers with Function.map: one candidate per GPU container."""

    def __init__(self, remote_fn):
        self.remote_fn = remote_fn

    def run(self, jobs: list[dict]) -> list[dict]:
        out = []
        for job, r in zip(jobs, self.remote_fn.map(jobs, return_exceptions=True)):
            if isinstance(r, Exception):
                r = {"ok": False, "stage": "infra", "wall_s": 0.0,
                     "error": f"Modal call failed: {type(r).__name__}: {str(r)[:500]}"}
            out.append(r)
        return out
