"""Parent-side wrapper: runs worker.py in a subprocess with a hard timeout and returns its JSON."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PKG_PARENT = str(Path(__file__).resolve().parents[1])


def evaluate_isolated(
    problem: str,
    candidate_src: str,
    *,
    measure_compile: bool = False,
    iters: int = 50,
    warmup: int = 10,
    timeout_s: int = 300,
    compile_mode: str = "default",
    baselines: str = "",
) -> dict:
    """Evaluate one candidate. Never raises for candidate problems: failures come back as ok=False."""
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="cand_") as tmp:
        cand = Path(tmp) / "candidate.py"
        out = Path(tmp) / "out.json"
        cand.write_text(candidate_src)
        cmd = [
            sys.executable, "-m", "autoresearch.worker",
            "--problem", problem, "--candidate", str(cand), "--out", str(out),
            "--iters", str(iters), "--warmup", str(warmup), "--compile-mode", compile_mode,
        ]
        if measure_compile:
            cmd.append("--measure-compile")
        if baselines:
            cmd += ["--baselines", baselines if isinstance(baselines, str) else "all"]
        env = {**os.environ, "PYTHONPATH": PKG_PARENT + os.pathsep + os.environ.get("PYTHONPATH", "")}
        try:
            proc = subprocess.run(
                cmd, cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout_s
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "timeout", "wall_s": round(time.time() - t0, 3),
                    "error": f"Evaluation exceeded {timeout_s}s (infinite loop, deadlock, or far too slow)."}
        if out.exists():
            res = json.loads(out.read_text())
        else:
            tail = (proc.stderr or proc.stdout or "")[-1800:]
            res = {"ok": False, "stage": "crash",
                   "error": f"Worker process died (exit {proc.returncode}). Last output:\n{tail}"}
        res["wall_s"] = round(time.time() - t0, 3)  # container-side time incl. process start
        return res
