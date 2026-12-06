"""Build the 3-minute pitch deck (deck/KernelForge_pitch.pptx). Numbers come from measured results (see README tables).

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

from lxml import etree

VOICE, IMAGE, CHAT = GREEN, ORANGE, BLUE


def noborder(ch):
    from pptx.oxml.ns import qn
    cs = ch._chartSpace
    sp = cs.find(qn("c:spPr"))
    if sp is None:
        sp = etree.SubElement(cs, qn("c:spPr"))
        cs.find(qn("c:chart")).addnext(sp)
    for c in list(sp):
        sp.remove(c)
    sp.append(etree.fromstring('<a:noFill xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'))
    sp.append(etree.fromstring('<a:ln xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:noFill/></a:ln>'))


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def wipe_in(s, shape, ms=2600):
    """Entrance animation on click: wipe from left (the search curve 'grows')."""
    sid = shape.shape_id
    xml = f'''<p:timing xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:tnLst><p:par>
<p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst><p:seq concurrent="1" nextAc="seek">
<p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst><p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>
<p:childTnLst><p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:par>
<p:cTn id="5" presetID="22" presetClass="entr" presetSubtype="8" fill="hold" nodeType="clickEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst>
<p:childTnLst><p:set><p:cBhvr><p:cTn id="6" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>
<p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>
<p:to><p:strVal val="visible"/></p:to></p:set><p:animEffect transition="in" filter="wipe(left)"><p:cBhvr><p:cTn id="7" dur="{ms}"/>
<p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl></p:cBhvr></p:animEffect></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>
</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>
<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'''
    s._element.append(etree.fromstring(xml))


def progress(tags):
    try:
        import build_demo
        return [(round(a, 1), round(b, 2)) for a, b in build_demo.progress(tags)]
    except Exception:
        return None


P_VOICE = progress(["val1", "main1"]) or [(0, 1.06), (24.3, 3.96), (63.7, 4.98), (102.9, 5.16)]
P_IMAGE = progress(["msda1"]) or [(0, 1.32), (5.1, 3.04), (74.5, 3.39), (85.1, 3.39)]

# ================================================================ 1 hook
s = slide()
text(s, 0.7, 0.55, 8, 0.4, "MOMENTUM HACKATHON · MODAL TRACK · AUTORESEARCH", size=13, color=GREEN, bold=True)
text(s, 0.7, 1.25, 12, 1.2, "KernelForge", size=66, bold=True)
text(s, 0.7, 2.4, 12, 0.6, "An AI research lab that makes AI models run faster, entirely on Modal", size=24, color=MUTED)
heads = [("5.2×", "faster than NVIDIA's own kernel for the same step, both on an H100", GREEN),
         ("+63%", "faster whole voice model than with NVIDIA's kernel (2.75× vs standard PyTorch)", GREEN),
         ("$23", "of open-model tokens and GPU time: one 1h45 search", TXT),
         ("100%", "on Modal: AI researcher, GPU lab, verification", TXT)]
for i, (big, small, c) in enumerate(heads):
    x = 0.7 + i * 3.03
    box(s, x, 3.55, 2.83, 2.65)
    text(s, x + 0.3, 3.75, 2.4, 1.0, big, size=50, bold=True, color=c)
    text(s, x + 0.3, 4.8, 2.35, 1.35, small, size=15, color=MUTED, spacing=1.12)
text(s, 0.7, 6.55, 12, 0.4, "[Team names]", size=15, color=DIM)
notes(s, "[~25 s] Hi, we're [names]. We built KernelForge: an AI research lab that makes AI models run faster, and it runs "
         "entirely on Modal. In under two hours, for about 23 dollars, it found code for one step of a voice AI model that is 5.2 times "
         "faster than the code NVIDIA's own engineers wrote for that same step, both on the same H100 GPU. The whole voice model "
         "runs 63 percent faster than with NVIDIA's code. Let me show you how.")

# ================================================================ 2 problem
s = slide()
kicker(s, "The problem")
title(s, "Every AI model runs on small GPU programs.\nOnly the popular ones get hand-tuned by experts.")
cards = [("Slow by default", "Everything outside the top few ops runs as generic code: slower, and you pay for it in GPU bills.", ORANGE),
         ("Experts are scarce", "Tuning one of these programs (a \"kernel\") takes a specialist days of write, test, time, repeat.", ORANGE),
         ("Unverified AI code", "AI-written kernels often run, look fine, and return wrong numbers, or claim speedups that are just noise.", ORANGE)]
for i, (h, b, c) in enumerate(cards):
    x = 0.7 + i * 4.05
    box(s, x, 3.0, 3.75, 3.2)
    text(s, x + 0.35, 3.25, 3.1, 0.5, h, size=22, bold=True, color=c)
    text(s, x + 0.35, 3.9, 3.1, 2.2, b, size=17, color=MUTED, spacing=1.15)
text(s, 0.7, 6.45, 12, 0.5, "So we built an AI researcher, and a lab that only lets verified results through.", size=18, bold=True)
notes(s, "[~30 s] Every AI model, whether a chatbot, a voice or an image model, runs on small GPU programs called kernels. "
         "The popular ones get hand-tuned by NVIDIA's experts. Everything else runs as slow generic code, and companies pay "
         "for that in GPU bills. Experts are scarce, and AI-written kernels are often silently wrong. So we built an AI "
         "researcher, and a lab that only lets verified results through.")

# ================================================================ 3 how (Modal)
s = slide()
kicker(s, "How it works · everything on Modal")
title(s, "One command. Modal runs the whole research loop.", size=32)
loop = [("1 · Researcher", "Open models (DeepSeek, Kimi)\nvia Modal Model APIs\npropose new code", "MODEL APIs"),
        ("2 · Lab", "Every idea runs on its own\nModal GPU, dozens\nin parallel", "GPUs · .map()"),
        ("3 · Referee", "Correct? Not cheating?\nFaster than the experts?\nMeasured, not guessed", "GPUs"),
        ("4 · Learn", "Results go back to the\nresearcher; the best ideas\nbreed the next round", "VOLUMES")]
w, gap, y = 2.75, 0.3, 2.35
for i, (h, b, tag) in enumerate(loop):
    x = 0.7 + i * (w + gap)
    box(s, x, y, w, 2.6, fill=CARD2, line=GREEN)
    text(s, x + 0.25, y + 0.2, w - 0.5, 0.3, "MODAL " + tag, size=11, bold=True, color=GREEN)
    text(s, x + 0.25, y + 0.55, w - 0.5, 0.5, h, size=21, bold=True)
    text(s, x + 0.25, y + 1.15, w - 0.4, 1.4, b, size=14, color=MUTED, spacing=1.15)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + w + 0.04), Inches(y + 1.15), Inches(0.22), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = rgb(GREEN); a.line.fill.background()
text(s, 0.7, 5.05, 12, 0.4, "↻  repeats unattended: runs detached on Modal, no laptop needed", size=15, color=GREEN, align=PP_ALIGN.CENTER)
for i, (b, t) in enumerate([("545", "experiments run on Modal GPUs"), ("123", "wrong kernels caught before they counted"), ("$0.15", "per experiment, all in")]):
    x = 0.7 + i * 4.05
    text(s, x, 5.55, 3.8, 0.7, b, size=40, bold=True, color=TXT)
    text(s, x, 6.25, 3.8, 0.4, t, size=14, color=MUTED)
notes(s, "[~40 s] Here's the loop, and every box runs on Modal. Open models on Modal's Model APIs act as the researcher and propose "
         "new code. Each idea runs on its own Modal GPU, dozens in parallel. A referee checks it's correct, not cheating, and "
         "times it against the experts' code on the same GPU. The results go back to the researcher, and the best ideas breed "
         "the next round. We type one command, and Modal runs the whole loop on its own, no laptop needed. 545 experiments, 123 wrong "
         "ones caught, about 15 cents each.")

# ================================================================ 4 autoresearch curve
s = slide()
kicker(s, "Autoresearch in action")
title(s, "Left alone, the AI beat the experts 5× on the same step", size=32)
ch_shape = progress_chart(s, 0.5, 1.75, 9.0, 5.1,
                          [("Voice AI: vs NVIDIA's code", P_VOICE, VOICE), ("Image AI: vs original authors' code", P_IMAGE, IMAGE)],
                          ymax=6, xmax=105)
ch_shape.has_legend = False
noborder(ch_shape)
gf = [sh for sh in s.shapes if sh.has_chart][-1]
wipe_in(s, gf)
box(s, 9.8, 2.2, 2.85, 4.5, fill=CARD)
stat(s, 10.1, 2.4, 2.5, "5.2×", "Voice AI, after 103 min, vs NVIDIA's hand-written code", color=VOICE, big_size=44)
stat(s, 10.1, 4.0, 2.5, "3.4×", "Image AI, after 85 min, vs the original research code", color=IMAGE, big_size=44)
text(s, 10.1, 5.65, 2.5, 0.9, "Dashed line = the experts' code (1×)", size=13, color=DIM)
notes(s, "[~35 s, click to animate] This is the research happening. Each step up is the AI finding a better idea. The dashed line "
         "is the experts' code. For a voice AI model it passed NVIDIA's own code within minutes and kept climbing, to five times "
         "faster after 103 minutes. On an image AI model it reached 3.4 times the original authors' code. No human touched the "
         "code in between.")

# ================================================================ 5 results + value
s = slide()
kicker(s, "Results · verified in the real models")
title(s, "Three AI models, verified faster in the real model", size=32)
res = [("Voice AI", "text-to-speech (BigVGAN)", "5.2×", "vs NVIDIA's own code", "2.75×", "whole model vs PyTorch\ncompiler, same sound", VOICE),
       ("Image AI", "object detection (Grounding DINO)", "3.4×", "vs the original research code", "1.3×", "whole model vs PyTorch\ncompiler, same detections", IMAGE),
       ("Chatbot", "Qwen3 language model", "1.07×", "vs PyTorch's own optimizer", "+6.5%", "faster prompt processing,\n99.4% same next word", CHAT)]
for i, (h, sub, a, al, b, bl, c) in enumerate(res):
    x = 0.7 + i * 4.05
    box(s, x, 2.15, 3.75, 3.35)
    text(s, x + 0.3, 2.3, 3.2, 0.45, h, size=22, bold=True, color=c)
    text(s, x + 0.3, 2.75, 3.2, 0.35, sub, size=12, color=DIM)
    text(s, x + 0.3, 3.15, 1.6, 0.7, a, size=36, bold=True, color=TXT)
    text(s, x + 1.95, 3.25, 1.6, 0.7, al, size=12, color=MUTED, spacing=1.05)
    text(s, x + 0.3, 4.15, 1.6, 0.7, b, size=36, bold=True, color=c)
    text(s, x + 1.95, 4.25, 1.7, 0.8, bl, size=12, color=MUTED, spacing=1.05)
box(s, 0.7, 5.75, 11.9, 0.95, fill=CARD2, line=GREEN)
text(s, 1.0, 5.75, 11.4, 0.95, [[("$23 once  →  ", {"bold": True, "color": GREEN, "size": 20}),
                                ("64% lower GPU bill for voice generation.   ", {"size": 17}),
                                ("Point it at your model. Modal does the rest.", {"bold": True, "size": 17, "color": GREEN})]],
     anchor=MSO_ANCHOR.MIDDLE)
notes(s, "[~45 s] And it holds up in the real models. In a voice AI model the whole model runs 2.75 times faster and sounds the same; "
         "we can play it for you. In image AI, detection is 1.3 times faster with identical detections. On a chatbot, Qwen3, "
         "where PyTorch's own optimizer is already good, it still found 7 percent at the operation and 6.5 percent faster prompt "
         "processing, with 99.4 percent of next-word predictions unchanged. The voice search cost 23 dollars once and cuts that GPU bill by 64 percent. "
         "Point it at your model, and Modal does the rest. Thank you.")

# ================================================================ backup
s = slide()
text(s, 0.7, 3.0, 12, 1.0, "Backup", size=48, bold=True, color=DIM)
text(s, 0.7, 4.0, 12, 0.6, "Referee · which open model researches best · new GPU · limits · demo page with audio", size=18, color=DIM)

s = slide()
kicker(s, "Backup · referee")
title(s, "We tested the referee before trusting it")
gates = [("Compiles", "errors fed back\nto the researcher"), ("Correct", "vs reference, on sizes\nthe AI never sees"),
         ("Honest", "rejects code that\nsecretly calls PyTorch"), ("Fair timing", "same GPU, same container\nas the expert code"),
         ("Re-checked", "finalists re-timed on\nfresh GPUs"), ("Real model", "dropped into the full\nmodel, outputs compared")]
for i, (h, b) in enumerate(gates):
    x = 0.7 + i * 2.03
    box(s, x, 2.4, 1.85, 2.1, fill=CARD2)
    text(s, x + 0.18, 2.55, 1.6, 0.5, h, size=19, bold=True, color=GREEN)
    text(s, x + 0.18, 3.15, 1.65, 1.2, b, size=13, color=MUTED, spacing=1.12)
text(s, 0.7, 4.9, 12, 1.6, [
    [("Planted broken kernels (wrong math, off-by-one, syntax error, a PyTorch cheat): all rejected.", {"size": 17})],
    [("Re-checking finalists caught our own fake progress: later \"improvements\" in one run were timing noise.", {"size": 17, "space": 10})],
    [("Voice AI audio: 66 dB signal-to-noise vs PyTorch, the same accuracy as NVIDIA's code.", {"size": 17, "space": 10})]], color=MUTED)

s = slide()
kicker(s, "Backup · which open model is the best researcher? (Chatbot op, same budget)")
title(s, "Swapping the researcher is one setting on Modal")
rows = [("Researcher (Modal Model APIs)", "Correct", "Tokens out", "Time", "vs torch.compile"),
        ("DeepSeek V4.1 Flash · thinking on", "16/18", "236k", "7 min", "1.07×"),
        ("DeepSeek V4.1 Flash · thinking off", "17/18", "18k", "40 s", "1.06×"),
        ("GLM-5.4", "18/18", "136k", "2 min", "1.06×"),
        ("Kimi K3.1 Pro", "16/18", "170k", "6.5 min", "1.06×"),
        ("Qwen3.8-2.4T", "–", "–", ">14 min", "stopped")]
tbl = s.shapes.add_table(len(rows), 5, Inches(0.7), Inches(2.3), Inches(11.9), Inches(3.3)).table
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid(); cell.fill.fore_color.rgb = rgb(CARD2 if r == 0 else CARD)
        cell.text = v
        p = cell.text_frame.paragraphs[0]
        p.runs[0].font.size = Pt(16); p.runs[0].font.name = FONT; p.runs[0].font.bold = r == 0
        p.runs[0].font.color.rgb = rgb(TXT if r else GREEN)
tbl.columns[0].width = Inches(4.7)
for c in range(1, 5):
    tbl.columns[c].width = Inches(1.8)
text(s, 0.7, 5.9, 12, 0.6, "All models hit the same ceiling; thinking cost 13× the tokens for ~1%. Spend budget on more experiments, not more thinking.",
     size=15, color=MUTED)

s = slide()
kicker(s, "Backup · new GPU, same lab")
title(s, "New GPU? Change one line, Modal re-tunes it in under 2 hours")
P_B200 = progress(["b200_1"]) or [(0, 3.57), (46.1, 3.94), (103.8, 4.02), (112.6, 4.02)]
noborder(progress_chart(s, 0.5, 2.0, 7.6, 4.8, [("Voice AI on NVIDIA B200 (vs NVIDIA's code)", P_B200, BLUE)], ymax=5, xmax=115))
box(s, 8.5, 2.2, 4.15, 4.5, fill=CARD)
stat(s, 8.85, 2.45, 3.6, "3.57× → 3.94×", "re-tuned for B200, re-checked on a fresh B200", color=BLUE, big_size=32)
stat(s, 8.85, 3.95, 3.6, "3.9×", "whole voice model vs PyTorch compiler on B200", color=TXT, big_size=36)
text(s, 8.85, 5.4, 3.6, 1.0, 'gpu="B200"', size=18, color=MUTED)

s = slide()
kicker(s, "Backup · honest limits", color=ORANGE)
title(s, "What we do not claim")
lims = [("Full text-to-speech apps gain less.", "The vocoder is 2–4% of a full request in IndexTTS; the 64% saving applies where it dominates (voice conversion, audio codecs, streaming)."),
        ("Image AI: equal to the original CUDA code end to end.", "Our edge there: no CUDA build, works with torch.compile, 3.4× at the operation."),
        ("Chatbot: not better than a hand-written CUDA kernel.", "+7% vs torch.compile at prompt sizes, a tie during generation; Qwen3 decode does not speed up (HF loop is CPU-bound)."),
        ("Costs", "Search $22–25 per op (tokens + GPU, from Modal billing). Whole hackathon incl. exploration: $141.")]
for i, (h, b) in enumerate(lims):
    y = 2.25 + i * 1.12
    text(s, 0.7, y, 12, 0.45, h, size=19, bold=True)
    text(s, 0.7, y + 0.45, 11.9, 0.6, b, size=14, color=MUTED)

out = os.path.join(ROOT, "deck", "KernelForge_pitch.pptx")
prs.save(out)
print(out)
