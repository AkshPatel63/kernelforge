"""The research loop: propose (LLM, parallel) -> evaluate (GPUs, parallel) -> select -> repeat.

Everything the report needs is written to out_dir as the run progresses:
    config.json        run configuration
    summary.json       rewritten after every round (the dashboard reads this live)
    archive.jsonl      one line per evaluated candidate (no source)
    candidates/*.py    every candidate's source
    best.py            best candidate by search score;  best_verified.py  best after re-verification
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .config import CPU_MEM_OVERHEAD, RunConfig, gpu_rate
from .prompts import build_messages

FIRST_WIN = 1.05  # "time to first win" threshold (speedup over the torch.compile baseline)
IMPROVE_MARGIN = 1.01


def _geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def extract_code(text: str) -> Optional[str]:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    return max(blocks, key=len).strip() + "\n" if blocks else None


def extract_idea(src: str) -> str:
    for line in src.splitlines()[:6]:
        m = re.match(r"\s*#\s*IDEA:\s*(.*)", line)
        if m:
            return m.group(1).strip()[:300]
    return ""


def _src_hash(src: str) -> str:
    body = "\n".join(l.rstrip() for l in src.splitlines() if l.strip() and not l.strip().startswith("#"))
    return hashlib.sha1(body.encode()).hexdigest()[:16]


@dataclass
class Candidate:
    id: str
    round: int
    parent: Optional[str]
    src: str
    notes: str
    result: dict
    correct: bool
    speedup_eager: float = 0.0
    speedup_compile_est: Optional[float] = None
    score: float = 0.0
    gpu_s: float = 0.0
    llm_usd: float = 0.0

    def meta(self) -> dict:
        return {
            "id": self.id, "round": self.round, "parent": self.parent, "notes": self.notes,
            "correct": self.correct, "score": round(self.score, 4), "speedup_eager": round(self.speedup_eager, 4),
            "speedup_compile_est": None if self.speedup_compile_est is None else round(self.speedup_compile_est, 4),
            "stage": self.result.get("stage"), "error": (self.result.get("error") or "")[:400],
            "gpu_s": round(self.gpu_s, 2), "llm_usd": round(self.llm_usd, 5),
            "hidden_failed": bool(self.result.get("hidden_failed")),
            "per_shape": self.result.get("per_shape"),
        }


class ResearchLoop:
    def __init__(self, problem, cfg: RunConfig, llm, backend, out_dir: str,
                 on_round: Optional[Callable[[], None]] = None, log: Callable[[str], None] = print):
        self.problem, self.cfg, self.llm, self.backend = problem, cfg, llm, backend
        self.out = Path(out_dir)
        (self.out / "candidates").mkdir(parents=True, exist_ok=True)
        self.on_round, self.log = on_round, log
        self.rng = random.Random(cfg.seed)
        self.archive: list[Candidate] = []
        self.seen: dict[str, Candidate] = {}
        self.baseline: dict = {}
        self.hw: dict = {}
        self.curve: list[dict] = []
        self.gpu_usd = self.llm_usd = 0.0
        self.gpu_s = 0.0
        self.tokens = {"in": 0, "out": 0}
        self.stage_counts: dict[str, int] = {}
        self.t0 = time.time()
        self.best: Optional[Candidate] = None
        self.verified: list[dict] = []
        self.status = "starting"
        self.stop_reason = ""
        self.rounds_done = 0
        self.first_win: Optional[dict] = None
        self._n = 0

    # ---- scoring -------------------------------------------------------------------------------
    def _score(self, res: dict):
        rows = res.get("per_shape") or []
        if not (res.get("ok") and rows):
            return 0.0, None
        se = _geomean([r["eager_ms"] / r["cand_ms"] for r in rows])
        est = []
        for r in rows:
            b = self.baseline.get(r["key"], {})
            if b.get("compile_ms") and b.get("eager_ms"):
                # normalise for machine drift using the eager time measured in the same container
                est.append(b["compile_ms"] * (r["eager_ms"] / b["eager_ms"]) / r["cand_ms"])
        sc = _geomean(est) if len(est) == len(rows) else None
        return se or 0.0, sc

    def _job(self, src: str, verify: bool = False, baseline: bool = False) -> dict:
        c = self.cfg
        return dict(
            problem=c.problem, candidate_src=src, measure_compile=verify or baseline,
            iters=c.verify_iters if verify else (100 if baseline else c.iters),
            warmup=c.warmup, timeout_s=c.timeout_s, compile_mode=c.compile_mode,
        )

    def _gpu_cost(self, results: list[dict]) -> float:
        s = sum(r.get("wall_s", 0.0) for r in results)
        self.gpu_s += s
        usd = s * gpu_rate(self.cfg.eval_gpu) * CPU_MEM_OVERHEAD
        self.gpu_usd += usd
        return usd

    # ---- candidate bookkeeping --------------------------------------------------------------
    def _register(self, src: str, parent: Optional[str], rnd: int, res: dict, llm_usd: float = 0.0) -> Candidate:
        self._n += 1
        se, sc = self._score(res)
        correct = bool(res.get("ok"))
        score = (sc if sc is not None else se) if correct else 0.0
        cand = Candidate(
            id=f"r{rnd:02d}c{self._n:03d}", round=rnd, parent=parent, src=src, notes=extract_idea(src),
            result=res, correct=correct, speedup_eager=se, speedup_compile_est=sc, score=score,
            gpu_s=res.get("wall_s", 0.0), llm_usd=llm_usd,
        )
        self.archive.append(cand)
        self.seen[_src_hash(src)] = cand
        stage = "ok" if correct else (res.get("stage") or "unknown")
        self.stage_counts[stage] = self.stage_counts.get(stage, 0) + 1
        (self.out / "candidates" / f"{cand.id}.py").write_text(src)
        with open(self.out / "archive.jsonl", "a") as f:
            f.write(json.dumps(cand.meta()) + "\n")
        if correct and (self.best is None or cand.score > self.best.score):
            self.best = cand
        return cand

    def _select_parents(self, n: int) -> list[Candidate]:
        correct = sorted([c for c in self.archive if c.correct], key=lambda c: c.score, reverse=True)
        seed = self.archive[0]
        if not correct:
            return [seed] * n
        if self.cfg.strategy == "greedy":
            return [correct[0]] * n
        top = correct[: self.cfg.top_k]
        weights = [1.0 / (i + 1) for i in range(len(top))]
        return [
            seed if self.rng.random() < self.cfg.explore_prob else self.rng.choices(top, weights)[0]
            for _ in range(n)
        ]

    def _recent_failures(self, k: int = 5) -> list[str]:
        seen, out = set(), []
        for c in reversed(self.archive[-4 * self.cfg.n_candidates:]):
            if c.correct:
                continue
            msg = (c.result.get("error") or c.result.get("stage") or "failed").strip().splitlines()
            line = (msg[-1] if c.result.get("stage") in ("import", "crash") and msg else msg[0] if msg else "failed")[:260]
            line = f"[{c.result.get('stage')}] {line}"
            key = line[:90]
            if key not in seen:
                seen.add(key)
                out.append(line)
            if len(out) >= k:
                break
        return out

    # ---- one proposal ------------------------------------------------------------------------
    def _propose(self, parent: Candidate, rnd: int, failures: list[str], inspirations: list[dict], temp: float):
        msgs = build_messages(
            self.problem, self.cfg, self.hw, self.baseline,
            parent={"src": parent.src, "score": parent.score, "speedup_eager": parent.speedup_eager,
                    "notes": parent.notes, "result": parent.result},
            inspirations=inspirations, failures=failures, round_idx=rnd,
        )
        text, usage = self.llm.chat(msgs, temperature=temp)
        return extract_code(text), usage

    # ---- persistence ----------------------------------------------------------------------------
    def _write_summary(self):
        elapsed = time.time() - self.t0
        n_ok = sum(1 for c in self.archive if c.correct)
        best = self.best
        summary = {
            "problem": self.cfg.problem, "title": self.problem.title, "tag": self.cfg.tag, "owner": self.cfg.owner,
            "status": self.status, "stop_reason": self.stop_reason, "strategy": self.cfg.strategy,
            "eval_gpu": self.cfg.eval_gpu, "hw": self.hw, "config": self.cfg.to_dict(),
            "baseline": self.baseline, "runtime_share": self.problem.runtime_share,
            "best": best.meta() if best else None,
            "verified": self.verified,
            "curve": self.curve,
            "costs": {"gpu_usd": round(self.gpu_usd, 4), "llm_usd": round(self.llm_usd, 4),
                      "gpu_s": round(self.gpu_s, 1), "tokens_in": self.tokens["in"], "tokens_out": self.tokens["out"]},
            "evals": {"total": len(self.archive), "correct": n_ok, "by_stage": self.stage_counts},
            "timing": {"elapsed_s": round(elapsed, 1), "serial_equiv_gpu_s": round(self.gpu_s, 1),
                       "parallel_factor": round(self.gpu_s / elapsed, 2) if elapsed > 0 else None},
            "first_win": self.first_win, "rounds_done": self.rounds_done,
            "updated_at": time.time(),
        }
        tmp = self.out / "summary.json.tmp"
        tmp.write_text(json.dumps(summary))
        os.replace(tmp, self.out / "summary.json")
        if best:
            (self.out / "best.py").write_text(best.src)

    def _checkpoint(self):
        self._write_summary()
        if self.on_round:
            try:
                self.on_round()
            except Exception as e:  # never let persistence kill the run
                self.log(f"on_round failed: {e}")

    # ---- main loop -----------------------------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        (self.out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))

        # 1) baselines (seed program + eager + torch.compile) on the target GPU
        self.status = "baseline"
        self._write_summary()
        base = self.backend.run([self._job(self.problem.seed_src, baseline=True)])[0]
        self._gpu_cost([base])
        if not base.get("ok"):
            self.status, self.stop_reason = "failed", f"seed program failed: {base.get('error')}"
            self._write_summary()
            raise RuntimeError(self.stop_reason)
        self.hw = {k: base.get(k) for k in ("gpu", "torch", "triton", "device")}
        self.baseline = {r["key"]: {"eager_ms": r["eager_ms"], "compile_ms": r.get("compile_ms")} for r in base["per_shape"]}
        seed = self._register(self.problem.seed_src, None, 0, base)
        self.log(f"[{cfg.problem}] baseline on {self.hw.get('gpu')}: "
                 + "; ".join(f"{k}: eager {v['eager_ms']:.3f} ms, compile {v['compile_ms'] or float('nan'):.3f} ms"
                             for k, v in self.baseline.items()))

        # 2) search
        self.status = "running"
        no_improve = 0
        for rnd in range(1, cfg.rounds + 1):
            if self.gpu_usd >= cfg.budget_usd:
                self.stop_reason = f"GPU budget reached (${self.gpu_usd:.2f})"
                break
            if cfg.llm_budget_usd and self.llm_usd >= cfg.llm_budget_usd:
                self.stop_reason = f"LLM budget reached (${self.llm_usd:.2f})"
                break
            if cfg.target_speedup and self.best and self.best.score >= cfg.target_speedup:
                self.stop_reason = f"target speedup {cfg.target_speedup}x reached"
                break
            if no_improve >= cfg.patience:
                self.stop_reason = f"no improvement for {cfg.patience} rounds"
                break

            prev_best = self.best.score if self.best else 0.0
            parents = self._select_parents(cfg.n_candidates)
            failures = self._recent_failures()
            correct = sorted([c for c in self.archive if c.correct], key=lambda c: c.score, reverse=True)
            inspirations = [{"score": c.score, "notes": c.notes} for c in correct[:3] if c.notes]
            temps = [self.rng.uniform(cfg.temp_lo, cfg.temp_hi) for _ in parents]

            # propose in parallel
            with ThreadPoolExecutor(cfg.llm_concurrency) as ex:
                futs = [ex.submit(self._propose, p, rnd, failures, inspirations, t) for p, t in zip(parents, temps)]
                proposals = []
                for f in futs:
                    try:
                        proposals.append(f.result())
                    except Exception as e:
                        self.log(f"[{cfg.problem}] LLM error: {e}")
                        proposals.append((None, {"in": 0, "out": 0}))
            round_llm_usd = 0.0
            jobs, meta, dup = [], [], 0
            for parent, (code, usage) in zip(parents, proposals):
                self.tokens["in"] += usage["in"]
                self.tokens["out"] += usage["out"]
                u = self.llm.cost(usage)
                self.llm_usd += u
                round_llm_usd += u
                if not code:
                    continue
                h = _src_hash(code)
                if h in self.seen:
                    dup += 1
                    continue
                self.seen[h] = parent  # reserve so duplicates inside this round are skipped too
                jobs.append(self._job(code))
                meta.append((parent, code))

            # evaluate in parallel on the backend (Modal: one GPU container per candidate)
            results = self.backend.run(jobs) if jobs else []
            round_gpu_usd = self._gpu_cost(results)
            per_cand_llm = round_llm_usd / max(1, len(jobs))
            for (parent, code), res in zip(meta, results):
                self._register(code, parent.id, rnd, res, per_cand_llm)

            self.rounds_done = rnd
            best_score = self.best.score if self.best else 0.0
            no_improve = 0 if best_score > prev_best * IMPROVE_MARGIN else no_improve + 1
            if self.first_win is None and best_score >= FIRST_WIN:
                self.first_win = {"round": rnd, "gpu_usd": round(self.gpu_usd, 3), "evals": len(self.archive)}
            self.curve.append({
                "round": rnd, "gpu_usd": round(self.gpu_usd, 4), "llm_usd": round(self.llm_usd, 4),
                "elapsed_s": round(time.time() - self.t0, 1), "best_score": round(best_score, 4),
                "n_evals": len(self.archive), "n_correct": sum(1 for c in self.archive if c.correct),
            })
            self.log(f"[{cfg.problem}] round {rnd}: {len(jobs)} evaluated ({dup} duplicates), "
                     f"{sum(1 for r in results if r.get('ok'))} correct, best {best_score:.3f}x, "
                     f"GPU ${self.gpu_usd:.2f} (+${round_gpu_usd:.2f}), LLM ${self.llm_usd:.2f}")
            self._checkpoint()
        else:
            self.stop_reason = f"completed {cfg.rounds} rounds"

        # 3) re-verify the top candidates with more iterations and in-worker torch.compile timing
        self.status = "verifying"
        self._write_summary()
        top = sorted([c for c in self.archive if c.correct and c.id != seed.id], key=lambda c: c.score, reverse=True)[:3]
        if top:
            vres = self.backend.run([self._job(c.src, verify=True) for c in top])
            self._gpu_cost(vres)
            for c, r in zip(top, vres):
                self.verified.append({
                    "id": c.id, "notes": c.notes, "ok": bool(r.get("ok")), "error": (r.get("error") or "")[:300],
                    "speedup_vs_eager": r.get("speedup_vs_eager"), "speedup_vs_compile": r.get("speedup_vs_compile"),
                    "per_shape": r.get("per_shape"),
                })
            ok = [v for v in self.verified if v["ok"]]
            if ok:
                best_v = max(ok, key=lambda v: v["speedup_vs_compile"] or v["speedup_vs_eager"] or 0)
                (self.out / "best_verified.py").write_text(next(c.src for c in top if c.id == best_v["id"]))
        self.status = "done"
        self._write_summary()
        if self.on_round:
            self.on_round()
        self.log(f"[{cfg.problem}] done: {self.stop_reason}")
        return json.loads((self.out / "summary.json").read_text())
