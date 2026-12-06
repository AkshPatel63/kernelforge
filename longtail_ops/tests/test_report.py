import json

from autoresearch import report


def fake_run(problem, owner, final, gpu_usd, status="done"):
    curve = [{"round": i + 1, "gpu_usd": gpu_usd * (i + 1) / 4, "llm_usd": 0.1 * (i + 1),
              "elapsed_s": 60 * (i + 1), "best_score": 1 + (final - 1) * (i + 1) / 4, "n_evals": 8 * (i + 1),
              "n_correct": 5 * (i + 1)} for i in range(4)]
    return {"problem": problem, "title": problem, "tag": "t", "owner": owner, "status": status, "strategy": "evo",
            "stop_reason": "completed", "hw": {"gpu": "H100", "torch": "2.x", "triton": "3.x"},
            "best": {"id": "r01c001", "notes": "fused", "score": final, "speedup_eager": final, "speedup_compile_est": final},
            "verified": [{"id": "r01c001", "notes": "fused", "ok": True, "speedup_vs_compile": final * 0.97,
                          "speedup_vs_eager": final * 1.5}],
            "curve": curve, "costs": {"gpu_usd": gpu_usd, "llm_usd": 0.4, "gpu_s": 3600, "tokens_in": 1, "tokens_out": 1},
            "evals": {"total": 32, "correct": 20, "by_stage": {"ok": 20, "correctness": 12}},
            "timing": {"elapsed_s": 240, "serial_equiv_gpu_s": 3600, "parallel_factor": 15.0},
            "first_win": {"round": 2, "gpu_usd": 1.2, "evals": 16}, "runtime_share": None}


def test_equal_spend_ranking_picks_the_better_arm():
    a, b = fake_run("a", "x", 2.0, 10.0), fake_run("b", "y", 1.3, 6.0)
    c_star, ranked = report.equal_spend_ranking([a, b])
    assert c_star == 6.0 and ranked[0][1]["problem"] == "a"


def test_html_and_markdown_render(tmp_path):
    runs = [fake_run("a", "x", 2.0, 10.0), fake_run("b", "y", 1.3, 6.0, status="running")]
    page = report.build_html(runs, refresh_s=20)
    assert "<svg" in page and "Amdahl" in page and "const rows" in page
    assert "http-equiv='refresh'" in page and "Which direction is better?" in page
    md = report.build_markdown(runs)
    assert "| a ·" in md and "At equal GPU spend ($6.00)" in md


def test_load_runs_merges_directories(tmp_path):
    for i, name in enumerate(["alice", "bob"]):
        d = tmp_path / name / "run" / "a"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(fake_run("a", name, 1.5 + i, 5.0)))
    (tmp_path / "bob" / "junk").mkdir()
    (tmp_path / "bob" / "junk" / "summary.json").write_text("{not json")
    runs = report.load_runs([tmp_path / "alice", tmp_path / "bob"])
    assert [r["owner"] for r in runs] == ["alice", "bob"]


def test_empty_report_does_not_crash():
    assert "No runs found" in report.build_html([])
