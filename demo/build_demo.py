"""Builds demo/index.html (static, no dependencies) from the run databases and result files.

    python3 status.py <tag>   (for each run, downloads to /tmp/shinka_status/<tag>)
    python3 demo/build_demo.py
"""
import glob
import html
import json
import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = "/tmp/shinka_status"


def progress(tags, offset_start=None):
    """best-so-far (minutes since start, speedup) over one or several chained runs."""
    pts, t_acc, best = [], 0.0, 0.0
    for tag in tags:
        c = sqlite3.connect(f"{S}/{tag}/programs.sqlite")
        rows = c.execute("select timestamp, combined_score, correct from programs order by timestamp").fetchall()
        t0 = rows[0][0]
        for ts, score, ok in rows:
            if ok and (score or 0) > best:
                best = score
                pts.append((t_acc + (ts - t0) / 60, best))
        t_acc += (rows[-1][0] - t0) / 60
        pts.append((t_acc, best))
    return pts


def run_stats(tags):
    n, wall = 0, 0.0
    for tag in tags:
        c = sqlite3.connect(f"{S}/{tag}/programs.sqlite")
        for (pm,) in c.execute("select private_metrics from programs"):
            n += 1
            wall += json.loads(pm or "{}").get("eval_wall_s", 0)
    return n, wall / 3600


SERIES = [  # (label, runs, css var, short end label)
    ("BigVGAN activation, H100", ["val1", "main1"], "--s1", "BigVGAN · H100"),
    ("Deformable attention, H100", ["msda1"], "--s2", "Deform. attention · H100"),
    ("BigVGAN activation, re-tuned for B200", ["b200_1"], "--s3", "BigVGAN · B200 re-tune"),
]


def line_chart(series):
    W, H, L, R, T, B = 760, 340, 56, 200, 18, 44
    xmax = max(p[0] for _, pts, _, _ in series for p in pts)
    ymax = 6.0
    X = lambda x: L + (W - L - R) * x / xmax
    Y = lambda y: T + (H - T - B) * (1 - y / ymax)
    legend = "".join(f'<span class="lg"><i style="background:var({var})"></i>{html.escape(label)}</span>' for label, _, var, _ in series)
    out = [f'<div class="legend">{legend}</div>',
           f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Best speedup over the expert kernel versus search time">']
    for y in range(0, 7):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(y):.1f}" y2="{Y(y):.1f}" class="grid"/>'
                   f'<text x="{L - 8}" y="{Y(y) + 4:.1f}" class="tick" text-anchor="end">{y}×</text>')
    for x in range(0, int(xmax) + 1, 20):
        out.append(f'<text x="{X(x):.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">{x}</text>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" class="axis" text-anchor="middle">minutes of autonomous search</text>')
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(1):.1f}" y2="{Y(1):.1f}" class="ref"/>'
               f'<text x="{W - R - 4}" y="{Y(1) - 6:.1f}" class="tick" text-anchor="end">expert kernel = 1×</text>')
    labels = []
    for label, pts, var, short in series:
        d, prev = [], None
        for x, y in pts:
            if prev is None:
                d.append(f"M{X(x):.1f},{Y(y):.1f}")
            else:
                d.append(f"H{X(x):.1f}V{Y(y):.1f}")
            prev = y
        out.append(f'<path d="{" ".join(d)}" fill="none" stroke="var({var})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y in pts[:-1]:
            out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="7" fill="transparent" class="hit" '
                       f'data-tip="{html.escape(label)}: {y:.2f}× after {x:.0f} min"/>')
        x, y = pts[-1]
        out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4.5" fill="var({var})" stroke="var(--surface)" stroke-width="2"/>')
        labels.append([Y(y), f"{y:.2f}×", short, var])
    labels.sort()
    for i in range(1, len(labels)):  # leader-free nudge only when needed (end values are far apart here)
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 30)
    for y, v, label, var in labels:
        out.append(f'<text x="{W - R + 10}" y="{y + 4:.1f}" class="endval">{v}</text>'
                   f'<text x="{W - R + 10}" y="{y + 18:.1f}" class="tick">{html.escape(label)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def bars(title, rows, unit="ms"):
    """rows: (label, value, is_ours). Horizontal bars, baselines neutral, ours accent."""
    W, rowh, L, R = 520, 30, 190, 70
    H = rowh * len(rows) + 10
    vmax = max(v for _, v, _ in rows)
    out = [f'<figure class="panel"><figcaption>{html.escape(title)}</figcaption>'
           f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">']
    for i, (label, v, ours) in enumerate(rows):
        y = 5 + i * rowh
        w = (W - L - R) * v / vmax
        cls = "bar ours" if ours else "bar"
        out.append(f'<text x="{L - 10}" y="{y + 16}" class="rowlab{" strong" if ours else ""}" text-anchor="end">{html.escape(label)}</text>')
        out.append(f'<path class="{cls}" d="M{L},{y + 4} h{max(w - 4, 0):.1f} a4,4 0 0 1 4,4 v8 a4,4 0 0 1 -4,4 h{-max(w - 4, 0):.1f} z" '
                   f'data-tip="{html.escape(label)}: {v:.1f} {unit}"/>')
        out.append(f'<text x="{L + w + 8:.1f}" y="{y + 16}" class="val">{v:.1f} {unit}</text>')
    out.append("</svg></figure>")
    return "\n".join(out)


def latest(pattern):
    fs = sorted(glob.glob(os.path.join(ROOT, "triage/results", pattern)))
    return json.load(open(fs[-1])) if fs else None


def main():
    series = [(label, progress(tags), var, short) for label, tags, var, short in SERIES]
    n_all, gpu_h = run_stats(["smoke1", "val1", "main1", "msda1", "b200_1", "l4_1"])

    e2e_h100 = latest("e2e_final_h100_*.json")[0]["variants"]
    e2e_b200 = latest("e2e_b200best_*.json")[0]["variants"]
    msda = {r["model"]: r["variants"] for r in latest("e2e_msda_final_gen181_*.json")}
    gd, m2f = msda["IDEA-Research/grounding-dino-tiny"], msda["facebook/mask2former-swin-tiny-coco-instance"]

    def vocoder(v):
        return [("PyTorch eager", v["eager"]["ms"], False), ("torch.compile", v["torch_compile"]["ms"], False),
                ("NVIDIA CUDA kernel", v["nvidia_cuda_kernel"]["ms"], False),
                ("ours + torch.compile", v["evolved_kernel+compile"]["ms"], True)]

    def det(v):
        return [("HF PyTorch eager", v["hf_eager"]["ms"], False), ("HF + torch.compile", v["hf_torch_compile"]["ms"], False),
                ("2020 CUDA kernel + compile", v["ddetr_cuda_2020+torch_compile"]["ms"], False),
                ("ours + torch.compile", v["evolved_kernel+torch_compile"]["ms"], True)]

    panels = "\n".join([
        bars("BigVGAN v2 vocoder, 10 s of speech, H100", vocoder(e2e_h100)),
        bars("BigVGAN v2 vocoder, 10 s of speech, B200 (kernel re-tuned for B200)", vocoder(e2e_b200)),
        bars("Grounding DINO tiny, one 800×1333 image, H100", det(gd)),
        bars("Mask2Former Swin-T, one 800×1333 image, H100", det(m2f)),
    ])
    best = {label: pts[-1][1] for label, pts, _, _ in series}
    tiles = [
        ("Candidate kernels evaluated", f"{n_all}"),
        ("GPU evaluation time", f"{gpu_h:.1f} h"),
        ("Best vs NVIDIA's own kernel", f"{best[SERIES[0][0]]:.2f}×"),
        ("Best vs Deformable-DETR kernel", f"{best[SERIES[1][0]]:.2f}×"),
    ]
    tiles_html = "".join(f'<div class="tile"><div class="tl">{a}</div><div class="tv">{b}</div></div>' for a, b in tiles)
    pre = "audio/final_h100/bigvgan_v2_24khz_100band_256x_"
    clips = [("Original recording", "original", None), ("PyTorch eager", "eager", e2e_h100["eager"]["ms"]),
             ("NVIDIA CUDA kernel", "nvidia_cuda_kernel", e2e_h100["nvidia_cuda_kernel"]["ms"]),
             ("Ours (evolved Triton kernel)", "evolved_kernel", e2e_h100["evolved_kernel"]["ms"])]
    audio = "".join(f'<div>{a}{f" · vocoder {ms:.1f} ms" if ms else ""}<audio controls preload="none" src="{pre}{f}.wav"></audio></div>'
                    for a, f, ms in clips)
    page = TEMPLATE.replace("__AUDIO__", audio).replace("__SNR_NV__", f'{e2e_h100["nvidia_cuda_kernel"]["snr_db_vs_eager"]:.1f}')
    page = page.replace("__SNR_OURS__", f'{e2e_h100["evolved_kernel"]["snr_db_vs_eager"]:.1f}')
    page = page.replace("__TILES__", tiles_html).replace("__LINE__", line_chart(series)).replace("__BARS__", panels)
    open(os.path.join(ROOT, "demo/index.html"), "w").write(page)
    print("wrote demo/index.html", tiles)


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Autoresearch for GPU kernels</title>
<style>
.viz-root{color-scheme:light;--surface:#ffffff;--text:#191919;--text2:#666666;--grid:#e6e6e6;--neutral:#b4b4b4;
  --s1:#257de0;--s2:#f47230;--s3:#00b894;--accent:#257de0;}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface:#191919;
  --text:#efefef;--text2:#9c9c9c;--grid:#333333;--neutral:#5c5c5c;--s1:#338ced;--s2:#e76624;--s3:#00a888;--accent:#338ced;}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface:#191919;--text:#efefef;--text2:#9c9c9c;--grid:#333333;
  --neutral:#5c5c5c;--s1:#338ced;--s2:#e76624;--s3:#00a888;--accent:#338ced;}
body{margin:0}
.viz-root{background:var(--surface);color:var(--text);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;
  padding:28px 36px;max-width:1120px;margin:auto;min-height:100vh}
h1{font-size:24px;margin:0 0 4px} h2{font-size:17px;margin:34px 0 6px} p.sub{color:var(--text2);margin:0 0 18px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0}
.tile{border:1px solid var(--grid);border-radius:10px;padding:12px 14px}
.tl{color:var(--text2);font-size:13px}.tv{font-size:26px;font-weight:600;margin-top:2px}
svg{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.ref{stroke:var(--text2);stroke-width:1}
.tick{fill:var(--text2);font-size:12px}.axis{fill:var(--text2);font-size:12px}
.endval{fill:var(--text);font-size:14px;font-weight:600}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:10px 28px}
.panel{margin:0}.panel figcaption{font-size:13px;color:var(--text2);margin:10px 0 2px}
.bar{fill:var(--neutral)}.bar.ours{fill:var(--accent)}
.rowlab{fill:var(--text2);font-size:12.5px}.rowlab.strong{fill:var(--text);font-weight:600}.val{fill:var(--text);font-size:12.5px}
.legend{display:flex;gap:18px;font-size:13px;color:var(--text2);margin:4px 0 6px}
.lg i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.note{color:var(--text2);font-size:13px;margin-top:8px}
.audio{display:grid;grid-template-columns:1fr 1fr;gap:10px 28px}.audio div{font-size:13px;color:var(--text2)}.audio audio{width:100%;margin-top:4px}
#tip{position:fixed;pointer-events:none;background:var(--text);color:var(--surface);font-size:12.5px;padding:5px 8px;
  border-radius:6px;opacity:0;transition:opacity .08s}
.hit,.bar{cursor:default}
</style></head>
<body><div class="viz-root">
<h1>Autoresearch for GPU kernels on Modal</h1>
<p class="sub">LLMs propose Triton kernels, Modal evaluates every candidate on its own GPU against hidden shapes,
the best seed the next generation. All numbers measured on the named GPU; speedups are against the best existing kernel.</p>
<div class="tiles">__TILES__</div>
<h2>Best kernel found versus search time</h2>
<p class="sub">Speedup of the best correct kernel over the expert-written CUDA kernel (NVIDIA's for BigVGAN; the
Deformable DETR authors' for deformable attention), total time over the real model shapes. BigVGAN starts from the 1.06× kernel an earlier 37-minute round evolved from
plain PyTorch (0.2×); the B200 run starts from the best H100 kernel.</p>
__LINE__
<h2>End to end, in the real models</h2>
<p class="sub">Full forward pass, median wall-clock. Output equal within fp32/TF32 noise (vocoder waveform SNR 66 dB vs
eager, same as torch.compile; detections identical).</p>
<div class="panels">__BARS__</div>
<p class="note">All bars measured with the final kernels shown above (BigVGAN gen137 / B200 gen107, deformable attention gen181).
Kernels handle serving batches beyond the CUDA grid limit (B×C &gt; 65535, checked up to 98k rows).</p>
<h2>Listen: same audio, faster</h2>
<p class="sub">10 s of LibriSpeech, mel → BigVGAN v2 24 kHz on an H100. Waveform SNR vs PyTorch eager:
NVIDIA kernel __SNR_NV__ dB, ours __SNR_OURS__ dB.</p>
<div class="audio">__AUDIO__</div>
</div>
<div id="tip" role="tooltip"></div>
<script>
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
  el.addEventListener('mousemove',e=>{tip.textContent=el.dataset.tip;tip.style.opacity=1;
    tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY-28)+'px';});
  el.addEventListener('mouseleave',()=>tip.style.opacity=0);});
</script>
</body></html>"""

if __name__ == "__main__":
    main()
