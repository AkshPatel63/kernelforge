"""Build the hackathon pitch deck (deck/KernelForge.pptx). Numbers come from measured results (see README tables).

    /tmp/pptx-venv/bin/python deck/build_deck.py
"""
import os
import sqlite3
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "demo"))

BG, CARD, CARD2 = "0B0F14", "141B24", "1B2430"
TXT, MUTED, DIM = "F2F5F8", "93A0B1", "5B6778"
GREEN, ORANGE, BLUE, GRAY = "7FEE64", "FF9F43", "5AB0FF", "4A5563"
FONT = "Helvetica Neue"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def rgb(h):
    return RGBColor.from_string(h)


def slide():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(BG)
    return s


def text(s, x, y, w, h, runs, size=20, color=TXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.05):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {size,color,bold}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = rgb(o.get("color", color))
        if isinstance(p, list) and p and "space" in p[0][1]:
            para.space_before = Pt(p[0][1]["space"])
    return tb


def box(s, x, y, w, h, fill=CARD, line=None, radius=0.08):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1.5)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def kicker(s, t, color=GREEN):
    text(s, 0.7, 0.45, 12, 0.4, t.upper(), size=13, color=color, bold=True)


def title(s, t, size=36):
    text(s, 0.7, 0.8, 12, 1.2, t, size=size, bold=True)


def footer(s, n):
    text(s, 0.7, 7.0, 8, 0.3, "KernelForge · autoresearch on Modal", size=10, color=DIM)
    text(s, 12.0, 7.0, 0.65, 0.3, str(n), size=10, color=DIM, align=PP_ALIGN.RIGHT)


def stat(s, x, y, w, big, small, color=GREEN, big_size=44):
    text(s, x, y, w, 0.8, big, size=big_size, bold=True, color=color)
    text(s, x, y + 0.85, w, 0.8, small, size=14, color=MUTED)


def style_axis(ax, size=12, color=MUTED, gridlines=False):
    ax.has_major_gridlines = gridlines
    if gridlines:
        ax.major_gridlines.format.line.color.rgb = rgb("26303C")
    ax.format.line.color.rgb = rgb("2A3441")
    ax.tick_labels.font.size = Pt(size)
    ax.tick_labels.font.color.rgb = rgb(color)
    ax.tick_labels.font.name = FONT


def hbars(s, x, y, w, h, rows, unit="ms", fmt="{:.1f}", label_size=14, max_v=None):
    """rows: [(label, value, color)] top to bottom."""
    cd = CategoryChartData()
    cd.categories = [r[0] for r in reversed(rows)]
    cd.add_series("v", [r[1] for r in reversed(rows)])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.font.name = FONT
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt.replace("{:.1f}", "0.0").replace("{:.2f}", "0.00") + f'" {unit}"'
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(label_size)
    dl.font.color.rgb = rgb(TXT)
    dl.font.bold = True
    ser = plot.series[0]
    for i, r in enumerate(reversed(rows)):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(r[2])
    style_axis(ch.category_axis, size=label_size, color=TXT)
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale = 0
    va.maximum_scale = (max_v or max(r[1] for r in rows)) * 1.28
    return ch


def step_xy(pts):
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        out += [(x1, y0), (x1, y1)]
    return out


def progress_chart(s, x, y, w, h, series, ymax, xmax, ref=True):
    cd = XyChartData()
    for name, pts, color in series:
        ser = cd.add_series(name)
        for px, py in step_xy(pts):
            ser.add_data_point(px, py)
    if ref:
        r = cd.add_series("Expert CUDA kernel = 1×")
        r.add_data_point(0, 1)
        r.add_data_point(xmax, 1)
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.name = FONT
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(13)
    ch.legend.font.color.rgb = rgb(MUTED)
    colors = [c for _, _, c in series] + ([DIM] if ref else [])
    for ser, c in zip(ch.plots[0].series, colors):
        ser.smooth = False
        ln = ser.format.line
        ln.color.rgb = rgb(c)
        ln.width = Pt(3.5 if c != DIM else 1.5)
        if c == DIM:
            ln.dash_style = 4  # dash
    xa, ya = ch.category_axis, ch.value_axis
    style_axis(xa, 12)
    style_axis(ya, 12, gridlines=True)
    xa.minimum_scale, xa.maximum_scale = 0, xmax
    ya.minimum_scale, ya.maximum_scale = 0, ymax
    ya.major_unit = 1
    ya.tick_labels.number_format = '0"×"'
    ya.tick_labels.number_format_is_linked = False
    xa.has_title = True
    xa.axis_title.text_frame.text = "minutes of autonomous search on Modal"
    p = xa.axis_title.text_frame.paragraphs[0]
    p.runs[0].font.size = Pt(12)
    p.runs[0].font.color.rgb = rgb(MUTED)
    p.runs[0].font.bold = False
    return ch


# ---------------------------------------------------------------- data
def progress(tags):
    try:
        import build_demo
        return [(round(a, 1), round(b, 2)) for a, b in build_demo.progress(tags)]
    except Exception:
        return None


P_BIG = progress(["val1", "main1"]) or [(0, 1.06), (24.3, 3.96), (63.7, 4.98), (102.9, 5.16)]
P_MSDA = progress(["msda1"]) or [(0, 1.32), (5.1, 3.04), (74.5, 3.39), (85.1, 3.39)]
P_B200 = progress(["b200_1"]) or [(0, 3.57), (46.1, 3.94), (103.8, 4.02), (112.6, 4.02)]

# ---------------------------------------------------------------- 1 title
s = slide()
text(s, 0.7, 0.6, 6, 0.4, "MODAL TRACK · AUTORESEARCH", size=13, color=GREEN, bold=True)
text(s, 0.7, 1.5, 12, 1.3, "KernelForge", size=72, bold=True)
text(s, 0.7, 2.75, 11.5, 0.8, "An autonomous research lab for GPU kernels that runs entirely on Modal",
     size=23, color=MUTED)
box(s, 0.7, 4.05, 11.9, 2.1, fill=CARD)
text(s, 1.1, 4.3, 11.2, 0.9, [[("$23", {"color": GREEN, "bold": True, "size": 54}),
                               ("  of open-weight LLM tokens and GPU time on Modal", {"size": 26, "color": TXT})]])
text(s, 1.1, 5.2, 11.2, 0.9, [[("→  a kernel ", {"size": 24}), ("5.2× faster than NVIDIA's own CUDA kernel", {"size": 24, "bold": True, "color": GREEN})],
                              [("    whole vocoder 2.75× faster than torch.compile, same audio", {"size": 18, "color": MUTED})]])
text(s, 0.7, 6.55, 12, 0.4, "Search, evaluation and validation all ran on Modal. The laptop only typed one command.",
     size=15, color=DIM)

# ---------------------------------------------------------------- 2 problem
s = slide()
kicker(s, "The problem")
title(s, "Vendors hand-tune the top 1% of ops.\nThe long tail runs slow, in production, every day.")
cards = [
    ("25×", "BigVGAN's anti-aliased activation in plain PyTorch is 25× slower than it could be. It runs in the vocoder of F5-TTS, IndexTTS, Seed-VC and more."),
    ("15×", "torch.compile (max-autotune) is still 15× off. Compilers don't fuse filter → activation → filter chains well."),
    ("~30%", "Deformable attention takes ~30% of Grounding DINO / Mask2Former in Hugging Face, running as pure PyTorch, with the 2020 CUDA kernel unmaintained."),
]
for i, (big, small) in enumerate(cards):
    x = 0.7 + i * 4.05
    box(s, x, 3.0, 3.75, 3.4)
    text(s, x + 0.35, 3.25, 3.1, 1.0, big, size=54, bold=True, color=ORANGE)
    text(s, x + 0.35, 4.4, 3.1, 1.9, small, size=15, color=MUTED, spacing=1.15)
footer(s, 2)

# ---------------------------------------------------------------- 3 the bet
s = slide()
kicker(s, "Our bet")
title(s, "Cheap open-weight models + elastic GPUs\n= research by brute force, with a strict referee")
pts = [
    ("Small-to-medium kernel problems", "One op, 100–400 lines of Triton. One LLM call = one complete experiment, so cheap models suffice."),
    ("Open-weight models on Modal Model APIs", "DeepSeek V4.1 Flash + Kimi K3.1 Pro, picked per call by a bandit. ~$0.12 of tokens per candidate kernel."),
    ("Every experiment on its own Modal GPU", "~10 s and ~$0.01 of H100 per candidate, dozens in parallel. The GPU is the judge, not the LLM."),
]
for i, (h, b) in enumerate(pts):
    y = 2.85 + i * 1.3
    box(s, 0.7, y, 0.12, 1.0, fill=GREEN, radius=0.5)
    text(s, 1.1, y - 0.02, 7.0, 0.5, h, size=22, bold=True)
    text(s, 1.1, y + 0.48, 7.2, 0.6, b, size=15, color=MUTED)
box(s, 8.9, 2.85, 3.75, 3.6, fill=CARD)
stat(s, 9.25, 3.1, 3.2, "$0.15", "average cost of one fully evaluated kernel experiment", big_size=48)
stat(s, 9.25, 4.75, 3.2, "545", "candidate kernels evaluated across 3 ops", color=TXT, big_size=40)
footer(s, 3)

# ---------------------------------------------------------------- 4 architecture
s = slide()
kicker(s, "Best use of Modal")
title(s, "Everything important runs on Modal")
steps = [
    ("Laptop", "one command:\nmodal run --detach", DIM, CARD),
    ("Modal Function", "research loop\n(detached, runs overnight)", GREEN, CARD2),
    ("Modal Model APIs", "DeepSeek V4.1 Flash\nKimi K3.1 Pro", GREEN, CARD2),
    ("Modal GPUs", "1 container per candidate\nH100 · B200 · .map() fan-out", GREEN, CARD2),
    ("Modal GPUs", "end-to-end check in\nthe real models", GREEN, CARD2),
]
w, gap, y = 2.2, 0.27, 2.75
for i, (h, b, c, f) in enumerate(steps):
    x = 0.7 + i * (w + gap)
    box(s, x, y, w, 1.85, fill=f, line=c if c == GREEN else None)
    text(s, x + 0.2, y + 0.22, w - 0.4, 0.5, h, size=18, bold=True, color=c if c == GREEN else TXT)
    text(s, x + 0.2, y + 0.75, w - 0.4, 1.0, b, size=13, color=MUTED, spacing=1.15)
    if i < len(steps) - 1:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + w + 0.03), Inches(y + 0.8), Inches(0.21), Inches(0.25))
        a.fill.solid(); a.fill.fore_color.rgb = rgb(DIM); a.line.fill.background()
box(s, 3.17, 4.85, 7.15, 0.75, fill=CARD)
text(s, 3.4, 4.85, 6.8, 0.75, [[("Modal Volume", {"bold": True, "color": GREEN}),
                                ("   every program, score and LLM call, so the loop survives restarts and feeds the dashboard",
                                 {"color": MUTED, "size": 14})]], size=15, anchor=MSO_ANCHOR.MIDDLE)
facts = [("1 line", "to re-target a new GPU:\ngpu=\"B200\""), ("0", "kernels built locally:\nno nvcc, no GPU on the laptop"),
         ("overnight", "laptop closed, Modal\nkept researching")]
for i, (b, t) in enumerate(facts):
    x = 0.7 + i * 4.05
    text(s, x, 5.9, 1.9, 0.6, b, size=28, bold=True, color=GREEN)
    text(s, x + 1.95, 5.92, 2.1, 0.8, t, size=13, color=MUTED, spacing=1.1)
footer(s, 4)

# ---------------------------------------------------------------- 5 referee
s = slide()
kicker(s, "Methodology")
title(s, "Only verified speed counts: every kernel passes the same referee")
gates = [
    ("Compiles", "Triton errors caught\nand fed back"),
    ("Correct", "vs reference on held-out\nshapes the LLM never sees"),
    ("Honest", "anti-cheat: no PyTorch\ncompute allowed"),
    ("Fast", "same GPU, same container:\neager · compile · expert kernel"),
    ("Re-verified", "fresh GPUs, repeated,\nbefore any claim"),
    ("Real model", "dropped into BigVGAN,\nQwen3, Grounding DINO"),
]
for i, (h, b) in enumerate(gates):
    x = 0.7 + i * 2.03
    box(s, x, 2.75, 1.85, 2.2, fill=CARD2)
    text(s, x + 0.18, 2.9, 0.5, 0.4, str(i + 1), size=14, bold=True, color=GREEN)
    text(s, x + 0.18, 3.3, 1.6, 0.5, h, size=20, bold=True)
    text(s, x + 0.18, 3.85, 1.65, 1.0, b, size=12, color=MUTED, spacing=1.12)
stat(s, 0.7, 5.35, 3.7, "123 of 545", "candidates rejected as wrong or broken, never timed", color=ORANGE, big_size=36)
stat(s, 4.75, 5.35, 3.7, "6 of 6", "planted test kernels (bugs, cheats) judged correctly when we tested the referee itself", color=TXT, big_size=36)
stat(s, 8.8, 5.35, 3.9, "66 dB", "vocoder waveform SNR vs PyTorch, same as torch.compile and NVIDIA", color=TXT, big_size=36)
footer(s, 5)

# ---------------------------------------------------------------- 6 result 1 progress
s = slide()
kicker(s, "Result 1 · BigVGAN v2 vocoder activation · H100")
title(s, "Beat NVIDIA's own CUDA kernel by 5.2× in 103 minutes")
progress_chart(s, 0.5, 2.0, 8.6, 4.85, [("Best kernel found (×  NVIDIA's kernel)", P_BIG, GREEN)], ymax=6, xmax=105)
box(s, 9.4, 2.2, 3.25, 4.5, fill=CARD)
stat(s, 9.7, 2.45, 2.8, "5.18×", "vs NVIDIA's hand-written CUDA kernel (re-verified, fresh H100)", big_size=46)
stat(s, 9.7, 4.0, 2.8, "14.7×", "vs torch.compile max-autotune", color=TXT, big_size=36)
stat(s, 9.7, 5.3, 2.8, "25.7×", "vs PyTorch eager", color=TXT, big_size=36)
footer(s, 6)

# ---------------------------------------------------------------- 7 result 1 e2e
s = slide()
kicker(s, "Result 1 · end to end")
title(s, "The whole vocoder: 2.75× faster than torch.compile, same audio")
text(s, 0.7, 1.95, 6, 0.4, "BigVGAN v2 24 kHz, 10 s of speech, H100, ms per forward", size=14, color=MUTED)
hbars(s, 0.5, 2.35, 7.6, 4.2, [("PyTorch eager", 81.0, GRAY), ("torch.compile", 51.7, GRAY),
                               ("NVIDIA CUDA kernel", 30.5, GRAY), ("Ours (+ compile)", 18.8, GREEN)])
box(s, 8.6, 2.2, 4.05, 4.5, fill=CARD)
stat(s, 8.95, 2.45, 3.5, "1.63×", "faster than with NVIDIA's kernel", big_size=46)
stat(s, 8.95, 4.0, 3.5, "532×", "real-time on one H100 (10 s audio in 18.8 ms)", color=TXT, big_size=36)
text(s, 8.95, 5.35, 3.5, 1.2, "▶  Demo: listen to original, PyTorch, NVIDIA and ours, side by side. Same sound.", size=15, color=GREEN)
footer(s, 7)

# ---------------------------------------------------------------- 8 result 2
s = slide()
kicker(s, "Result 2 · multi-scale deformable attention · H100", color=ORANGE)
title(s, "3.4× faster than the Deformable-DETR CUDA kernel, no CUDA build needed")
progress_chart(s, 0.5, 2.0, 6.3, 4.85, [("Best kernel found (×  2020 CUDA kernel)", P_MSDA, ORANGE)], ymax=4, xmax=90)
text(s, 7.2, 2.05, 5.5, 0.4, "End to end, one 800×1333 image, ms (with torch.compile)", size=14, color=MUTED)
text(s, 7.2, 2.5, 5.5, 0.35, "Grounding DINO tiny", size=15, bold=True)
hbars(s, 7.0, 2.75, 5.8, 1.85, [("HF + compile", 62.3, GRAY), ("2020 CUDA kernel", 47.3, GRAY), ("Ours", 47.0, ORANGE)], label_size=13)
text(s, 7.2, 4.65, 5.5, 0.35, "Mask2Former Swin-T", size=15, bold=True)
hbars(s, 7.0, 4.9, 5.8, 1.85, [("HF + compile", 31.1, GRAY), ("2020 CUDA kernel", 24.1, GRAY), ("Ours", 22.6, ORANGE)], label_size=13)
footer(s, 8)

# ---------------------------------------------------------------- 9 insight across 3 ops
s = slide()
kicker(s, "What three ops taught us")
title(s, "AI search wins big in the long tail, not where compilers already shine")
hbars(s, 0.5, 2.2, 7.4, 3.6, [("RMSNorm + residual (Qwen3)", 1.07, BLUE), ("Deformable attention", 3.39, ORANGE),
                              ("BigVGAN activation", 5.18, GREEN)], unit="×", fmt="{:.2f}", label_size=15)
text(s, 0.7, 5.85, 7.2, 0.8, "Speedup over the best existing implementation (torch.compile for RMSNorm, expert CUDA kernels otherwise), H100",
     size=13, color=DIM)
box(s, 8.3, 2.2, 4.35, 4.45, fill=CARD)
text(s, 8.65, 2.45, 3.8, 4.0, [
    [("Mainstream op", {"bold": True, "size": 18, "color": BLUE})],
    [("RMSNorm: compiler is already near-optimal. AI ties it, +7% at prefill; Qwen3 prefill 6.5% faster.", {"size": 14, "color": MUTED})],
    [("Long-tail ops", {"bold": True, "size": 18, "color": GREEN, "space": 18})],
    [("No compiler coverage, old hand-written kernels: 3–5× over the experts within ~1 h each.", {"size": 14, "color": MUTED})],
    [("→ Point the lab at the long tail.", {"bold": True, "size": 17, "color": TXT, "space": 18})],
], spacing=1.12)
footer(s, 9)

# ---------------------------------------------------------------- 10 new GPU
s = slide()
kicker(s, "New hardware, same lab", color=BLUE)
title(s, "New GPU? Change one line and let Modal re-tune overnight")
progress_chart(s, 0.5, 2.0, 7.6, 4.85, [("B200 re-tune, started from the H100 kernel (× NVIDIA)", P_B200, BLUE)], ymax=5, xmax=115)
box(s, 8.5, 2.2, 4.15, 4.5, fill=CARD)
stat(s, 8.85, 2.45, 3.6, "3.57× → 3.94×", "vs NVIDIA's kernel on B200, re-verified on a fresh B200", color=BLUE, big_size=34)
stat(s, 8.85, 3.95, 3.6, "3.9×", "whole vocoder vs torch.compile on B200 (45.1 → 11.5 ms)", color=TXT, big_size=36)
text(s, 8.85, 5.35, 3.6, 1.2, 'evaluate.with_options(gpu="B200")\n+ GPU spec in the prompt', size=14, color=MUTED)
footer(s, 10)

# ---------------------------------------------------------------- 11 economics
s = slide()
kicker(s, "Economics")
title(s, "Spend $23 once, save 64% of the vocoder GPU bill forever")
box(s, 0.7, 2.2, 3.9, 4.45, fill=CARD)
text(s, 1.0, 2.4, 3.4, 0.4, "ONE-TIME SEARCH COST", size=12, bold=True, color=MUTED)
for i, (op, c) in enumerate([("BigVGAN · H100", "$23"), ("Deformable attn · H100", "$25"), ("BigVGAN · B200 re-tune", "$22")]):
    y = 2.95 + i * 0.85
    text(s, 1.0, y, 2.4, 0.5, op, size=16)
    text(s, 3.2, y - 0.05, 1.2, 0.5, c, size=24, bold=True, color=GREEN, align=PP_ALIGN.RIGHT)
text(s, 1.0, 5.6, 3.4, 0.9, "LLM tokens + GPU evaluation, from Modal billing. Whole hackathon incl. exploration: $141.",
     size=12, color=DIM, spacing=1.1)
text(s, 5.0, 2.2, 7.6, 0.4, "H100 cost to vocode 1 million hours of audio ($4 / GPU-hour)", size=14, color=MUTED)
hbars(s, 4.8, 2.55, 7.9, 2.9, [("torch.compile", 20.7, GRAY), ("NVIDIA kernel", 12.2, GRAY), ("Ours", 7.5, GREEN)],
      unit="k$", label_size=15)
text(s, 5.0, 5.55, 7.6, 1.1, [[("Pays back after ~1,750 audio hours", {"bold": True, "size": 20, "color": GREEN})],
                              [("vs torch.compile; ~4,900 h vs NVIDIA's kernel. Measured at batch 1, H100.", {"size": 13, "color": MUTED})]])
footer(s, 11)

# ---------------------------------------------------------------- 12 honest limits
s = slide()
kicker(s, "Honest limits", color=ORANGE)
title(s, "What we do not claim")
lims = [
    ("Whole TTS pipelines gain less.", "In IndexTTS the vocoder is only 2–4% of a request (the LLM stage dominates). The 64% saving applies to vocoder-bound work: codecs, voice conversion, streaming TTS."),
    ("Detection: equal to the 2020 kernel end to end.", "Once any fast kernel is used, deformable attention stops being the bottleneck. Our edge there: pure Triton, no nvcc build, works with torch.compile."),
    ("Mainstream ops: small gains.", "RMSNorm ties torch.compile at decode sizes; Qwen3 decode does not speed up (HF decode is CPU-bound)."),
    ("Re-tuning on B200 gains ~10% at op level,", "which barely moves the vocoder; the big jump comes from the first kernel."),
]
for i, (h, b) in enumerate(lims):
    y = 2.3 + i * 1.12
    text(s, 0.7, y, 12, 0.45, h, size=19, bold=True)
    text(s, 0.7, y + 0.45, 11.9, 0.6, b, size=14, color=MUTED)
footer(s, 12)

# ---------------------------------------------------------------- 13 next / close
s = slide()
kicker(s, "What's next")
title(s, "A kernel lab for every long-tail op, on every new GPU")
nx = [("Kernel library", "Drop-in Triton kernels for long-tail ops (vocoders, codecs, detection heads); pip install, no CUDA build."),
      ("Kernel-as-a-service", "Point it at your model: we profile, pick the slow long-tail ops, evolve and validate kernels on Modal, you pay per op."),
      ("Auto re-tune", "Each new GPU generation (B200, B300, …) triggers an overnight re-tune on Modal.")]
for i, (h, b) in enumerate(nx):
    x = 0.7 + i * 4.05
    box(s, x, 2.6, 3.75, 2.6)
    text(s, x + 0.35, 2.85, 3.1, 0.5, h, size=21, bold=True, color=GREEN)
    text(s, x + 0.35, 3.45, 3.1, 1.7, b, size=15, color=MUTED, spacing=1.15)
text(s, 0.7, 5.75, 12, 0.8, [[("Point it at your slowest op. ", {"bold": True, "size": 30}),
                              ("Modal does the rest.", {"bold": True, "size": 30, "color": GREEN})]])
footer(s, 13)

out = os.path.join(ROOT, "deck", "KernelForge.pptx")
prs.save(out)
print(out)
