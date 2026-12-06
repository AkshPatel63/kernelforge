"""Builds the comparison report (HTML + Markdown) from the summary.json files of one or more runs.

No torch / modal imports: runs on a laptop, in the dashboard container, or in CI.

    python -m autoresearch.report results/ [more_dirs ...] --out report.html [--md report.md]

Merging teammates: every teammate downloads their volume (`modal volume get autoresearch-results runs ./results_<name>`)
and you point this at all the folders.
"""
from __future__ import annotations

import argparse
import html
import json
import time
from pathlib import Path

COLORS = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#be185d", "#4b5563"]


def load_runs(roots) -> list[dict]:
    runs = []
    for root in roots:
        for p in sorted(Path(root).rglob("summary.json")):
            try:
                d = json.loads(p.read_text())
            except Exception:
                continue
            d["path"] = str(p.parent)
            runs.append(d)
    runs.sort(key=lambda r: (r.get("problem", ""), r.get("owner", ""), r.get("tag", "")))
    return runs


def run_label(r: dict) -> str:
    return f"{r.get('problem')} · {r.get('owner')}/{r.get('tag')} · {r.get('strategy')}"


def final_speedup(r: dict):
    """(value, source): verified speedup vs torch.compile if available, else best search estimate."""
    ok = [v for v in r.get("verified") or [] if v.get("ok")]
    if ok:
        best = max(ok, key=lambda v: v.get("speedup_vs_compile") or v.get("speedup_vs_eager") or 0)
        val = best.get("speedup_vs_compile") or best.get("speedup_vs_eager")
        src = "verified vs compile" if best.get("speedup_vs_compile") else "verified vs eager"
        return val, src
    b = r.get("best")
    if b:
        est = b.get("speedup_compile_est")
        return (est or b.get("speedup_eager")), ("search estimate vs compile" if est else "search estimate vs eager")
    return None, "-"


def best_at_cost(r: dict, usd: float):
    best = None
    for pt in r.get("curve") or []:
        if pt["gpu_usd"] <= usd:
            best = pt["best_score"]
    return best


def equal_spend_ranking(runs: list[dict]):
    live = [r for r in runs if r.get("curve")]
    if len(live) < 2:
        return None, []
    c_star = min(r["curve"][-1]["gpu_usd"] for r in live)
    ranked = sorted(((best_at_cost(r, c_star) or 0.0, r) for r in live), key=lambda t: t[0], reverse=True)
    return c_star, ranked


def _fmt(x, nd=2, suffix="×"):
    return "–" if x is None else f"{x:.{nd}f}{suffix}"


def svg_chart(runs: list[dict], w: int = 720, h: int = 300) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 16, 16, 44
    series = [(r, r["curve"]) for r in runs if r.get("curve")]
    if not series:
        return "<p class='muted'>No rounds finished yet.</p>"
    xmax = max(pt["gpu_usd"] for _, c in series for pt in c) or 1.0
    ymax = max(pt["best_score"] for _, c in series for pt in c)
    ymax = max(ymax * 1.1, 1.2)
    ymin = min(1.0, min(pt["best_score"] for _, c in series for pt in c)) * 0.95

    def X(v):
        return pad_l + (w - pad_l - pad_r) * v / xmax

    def Y(v):
        return pad_t + (h - pad_t - pad_b) * (1 - (v - ymin) / (ymax - ymin))

    out = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='best speedup vs spend'>"]
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        out.append(f"<line x1='{pad_l}' x2='{w - pad_r}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='#e5e7eb'/>")
        out.append(f"<text x='{pad_l - 8}' y='{Y(v) + 4:.1f}' text-anchor='end' font-size='11' fill='#6b7280'>{v:.2f}×</text>")
    for i in range(5):
        v = xmax * i / 4
        out.append(f"<text x='{X(v):.1f}' y='{h - 24}' text-anchor='middle' font-size='11' fill='#6b7280'>${v:.1f}</text>")
    out.append(f"<text x='{(pad_l + w - pad_r) / 2:.0f}' y='{h - 6}' text-anchor='middle' font-size='12' fill='#374151'>Modal GPU spend (estimated)</text>")
    out.append(f"<line x1='{pad_l}' x2='{w - pad_r}' y1='{Y(1.0):.1f}' y2='{Y(1.0):.1f}' stroke='#9ca3af' stroke-dasharray='4 4'/>")
    out.append(f"<text x='{w - pad_r}' y='{Y(1.0) - 4:.1f}' text-anchor='end' font-size='11' fill='#6b7280'>torch.compile = 1.0×</text>")
    for i, (r, c) in enumerate(series):
        col = COLORS[i % len(COLORS)]
        pts, prev = [], None
        for pt in c:
            x, y = X(pt["gpu_usd"]), Y(pt["best_score"])
            if prev is not None:
                pts.append(f"{x:.1f},{prev:.1f}")
            pts.append(f"{x:.1f},{y:.1f}")
            prev = y
        out.append(f"<polyline fill='none' stroke='{col}' stroke-width='2.2' points='{' '.join(pts)}'/>")
        lx, ly = X(c[-1]["gpu_usd"]), Y(c[-1]["best_score"])
        out.append(f"<circle cx='{lx:.1f}' cy='{ly:.1f}' r='3.5' fill='{col}'/>")
    out.append("</svg>")
    legend = "".join(
        f"<span style='margin-right:14px'><i style='display:inline-block;width:10px;height:10px;background:{COLORS[i % len(COLORS)]};border-radius:2px;margin-right:5px'></i>{html.escape(run_label(r))}</span>"
        for i, (r, _) in enumerate(series)
    )
    return "".join(out) + f"<div class='legend'>{legend}</div>"


def build_markdown(runs: list[dict]) -> str:
    rows = ["| run | status | final speedup | basis | evals (ok) | GPU $ | LLM $ | first win |", "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        v, basis = final_speedup(r)
        c, e = r.get("costs", {}), r.get("evals", {})
        fw = r.get("first_win")
        rows.append(
            f"| {run_label(r)} | {r.get('status')} | {_fmt(v)} | {basis} | {e.get('total', 0)} ({e.get('correct', 0)}) "
            f"| ${c.get('gpu_usd', 0):.2f} | ${c.get('llm_usd', 0):.2f} | "
            + (f"round {fw['round']}, ${fw['gpu_usd']:.2f}" if fw else "–") + " |"
        )
    c_star, ranked = equal_spend_ranking(runs)
    if c_star is not None:
        rows.append("")
        rows.append(f"At equal GPU spend (${c_star:.2f}): " + " > ".join(f"{run_label(r)} {_fmt(v)}" for v, r in ranked))
    return "\n".join(rows)


def build_html(runs: list[dict], refresh_s: int = 0) -> str:
    esc = html.escape
    total_evals = sum(r.get("evals", {}).get("total", 0) for r in runs)
    gpu_s = sum(r.get("costs", {}).get("gpu_s", 0) for r in runs)
    wall = max((r.get("timing", {}).get("elapsed_s", 0) for r in runs), default=0)
    gpu_usd = sum(r.get("costs", {}).get("gpu_usd", 0) for r in runs)
    llm_usd = sum(r.get("costs", {}).get("llm_usd", 0) for r in runs)
    par = (gpu_s / wall) if wall else 0
    cards = [
        ("Candidates evaluated", f"{total_evals:,}"),
        ("GPU time used", f"{gpu_s / 3600:.2f} h"),
        ("Wall-clock", f"{wall / 60:.0f} min"),
        ("Avg. GPUs busy", f"{par:.1f}"),
        ("Modal GPU spend (est.)", f"${gpu_usd:.2f}"),
        ("LLM spend", f"${llm_usd:.2f}"),
    ]
    cards_html = "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in cards)

    rows = []
    for r in runs:
        v, basis = final_speedup(r)
        c, e, fw = r.get("costs", {}), r.get("evals", {}), r.get("first_win")
        stages = ", ".join(f"{k}:{n}" for k, n in sorted((e.get("by_stage") or {}).items(), key=lambda kv: -kv[1]))
        rows.append(
            "<tr>"
            f"<td><b>{esc(str(r.get('problem')))}</b><br><span class='muted'>{esc(str(r.get('owner')))}/{esc(str(r.get('tag')))} · {esc(str(r.get('strategy')))}</span></td>"
            f"<td>{esc(str(r.get('status')))}<br><span class='muted'>{esc(str(r.get('stop_reason') or ''))}</span></td>"
            f"<td class='big'>{_fmt(v)}<br><span class='muted'>{esc(basis)}</span></td>"
            f"<td>{e.get('total', 0)} <span class='muted'>({e.get('correct', 0)} correct)</span><br><span class='muted'>{esc(stages)}</span></td>"
            f"<td>${c.get('gpu_usd', 0):.2f} <span class='muted'>GPU</span><br>${c.get('llm_usd', 0):.2f} <span class='muted'>LLM</span></td>"
            f"<td>{('round %d · $%.2f' % (fw['round'], fw['gpu_usd'])) if fw else '–'}</td>"
            "</tr>"
        )
    table = (
        "<table><thead><tr><th>Problem</th><th>Status</th><th>Speedup vs torch.compile</th><th>Evaluations</th>"
        "<th>Spend</th><th>First win (&gt;1.05×)</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        if rows else "<p class='muted'>No runs found yet.</p>"
    )

    c_star, ranked = equal_spend_ranking(runs)
    verdict = ""
    if c_star is not None:
        items = "".join(
            f"<li><b>{_fmt(v)}</b> &nbsp;{esc(run_label(r))}</li>" for v, r in ranked
        )
        verdict = (
            f"<div class='verdict'><b>Which direction is better?</b> Compared at equal Modal spend (${c_star:.2f}, "
            f"the smallest spend any run has reached), best speedup found so far:<ol>{items}</ol></div>"
        )

    detail = []
    for r in runs:
        top = [v for v in r.get("verified") or []]
        li = "".join(
            f"<li><b>{_fmt(v.get('speedup_vs_compile') or v.get('speedup_vs_eager'))}</b> "
            f"<span class='muted'>({'ok' if v.get('ok') else 'failed re-verification'})</span> {esc(v.get('notes') or '')}</li>"
            for v in top
        )
        b = r.get("best") or {}
        detail.append(
            f"<details><summary>{esc(run_label(r))}</summary>"
            f"<p class='muted'>GPU: {esc(str((r.get('hw') or {}).get('gpu')))} · torch {esc(str((r.get('hw') or {}).get('torch')))} · triton {esc(str((r.get('hw') or {}).get('triton')))}</p>"
            f"<p>Best search candidate: <code>{esc(str(b.get('id', '-')))}</code> – {esc(str(b.get('notes') or ''))}</p>"
            f"<p><b>Re-verified top candidates</b> (200 iterations, torch.compile timed in the same process):</p><ul>{li or '<li class=muted>pending</li>'}</ul>"
            f"<p class='muted'>Artifacts: <code>{esc(r.get('path', ''))}</code> (best.py, best_verified.py, archive.jsonl)</p></details>"
        )

    calc_rows = []
    for i, r in enumerate(runs):
        v, basis = final_speedup(r)
        share = r.get("runtime_share")
        calc_rows.append({"label": run_label(r), "s": v, "p": share if share is not None else 0.3,
                          "measured": share is not None})
    data_js = json.dumps(calc_rows).replace("</", "<\\/")

    refresh = f"<meta http-equiv='refresh' content='{refresh_s}'>" if refresh_s else ""
    return f"""<!doctype html><html><head><meta charset='utf-8'>{refresh}
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Autoresearch: GPU kernel optimization on Modal</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f9fafb;color:#111827}}
main{{max-width:1000px;margin:0 auto;padding:28px 20px 60px}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;margin:34px 0 10px}}
.muted{{color:#6b7280;font-size:13px}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px}} .k{{font-size:12px;color:#6b7280}} .v{{font-size:22px;font-weight:650}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden}}
th,td{{text-align:left;padding:10px 12px;border-bottom:1px solid #f3f4f6;vertical-align:top}} th{{font-size:12px;color:#6b7280;background:#f9fafb}}
.big{{font-size:20px;font-weight:650}} .verdict{{background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:12px 16px;margin-top:14px}}
.legend{{font-size:12px;color:#374151;margin-top:6px}} details{{background:#fff;border:1px solid #e5e7eb;border-radius:8px;padding:8px 14px;margin:8px 0}}
input{{width:90px;padding:3px 6px}} code{{background:#f3f4f6;padding:1px 5px;border-radius:4px}}
.warn{{color:#b45309}}
</style></head><body><main>
<h1>Autoresearch: LLM-driven GPU kernel optimization on Modal</h1>
<div class='muted'>Generated {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}. Each candidate is correctness-checked on hidden shapes and value ranges, then timed against eager PyTorch and torch.compile on the same GPU.</div>
<div class='cards'>{cards_html}</div>
<h2>Runs</h2>{table}{verdict}
<h2>Best speedup vs spend</h2>{svg_chart(runs)}
<h2>What would this save? (Amdahl projection)</h2>
<p class='muted'>Savings = share · (1 − 1/speedup). The <b>share</b> is the fraction of the real model's GPU time spent in the optimized op; it is only trustworthy if you measured it with a profiler (rows marked <span class='warn'>assumed</span> use a placeholder).</p>
Monthly GPU bill of the workload: $<input id='spend' type='number' value='10000' min='0' step='500'>
<table id='calc'><thead><tr><th>Run</th><th>Op speedup</th><th>Share of runtime</th><th>End-to-end speedup</th><th>GPU cost saved</th><th>Per month</th></tr></thead><tbody></tbody></table>
<h2>Details</h2>{''.join(detail)}
</main>
<script>
const rows = {data_js};
const tb = document.querySelector('#calc tbody'), spend = document.querySelector('#spend');
function render() {{
  tb.innerHTML = '';
  rows.forEach((r, i) => {{
    const s = r.s || 1, p = r.p;
    const e2e = 1 / ((1 - p) + p / Math.max(s, 1e-9)), save = Math.max(0, p * (1 - 1 / s));
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${{r.label}}</td><td>${{s.toFixed(2)}}×</td>
      <td><input type=number min=0 max=1 step=0.05 value=${{p}} data-i=${{i}}> ${{r.measured ? '' : '<span class=warn>assumed</span>'}}</td>
      <td>${{e2e.toFixed(3)}}×</td><td>${{(save*100).toFixed(1)}}%</td><td>$${{(save * (+spend.value)).toLocaleString(undefined,{{maximumFractionDigits:0}})}}</td>`;
    tb.appendChild(tr);
  }});
  tb.querySelectorAll('input').forEach(el => el.addEventListener('change', e => {{ rows[+e.target.dataset.i].p = +e.target.value; rows[+e.target.dataset.i].measured = true; render(); }}));
}}
spend.addEventListener('input', render); render();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="report.html")
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    runs = load_runs(a.roots)
    Path(a.out).write_text(build_html(runs))
    print(f"{len(runs)} runs -> {a.out}")
    if a.md:
        Path(a.md).write_text(build_markdown(runs))
    print(build_markdown(runs))


if __name__ == "__main__":
    main()
