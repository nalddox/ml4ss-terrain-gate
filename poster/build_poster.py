"""Build poster/jbarner_poster.pptx from the SoE template (never edited in place).

  python poster/build_poster.py      # needs python-pptx (not in the project env: pip install python-pptx)

Keeps the template's frame (background, column panels, logo, title box, section-header style), deletes its
placeholder content and the instruction/guideline slides, and adds this project's text, diagrams, table and
figures. Numbers come from report/tables/numbers.tex and experiments/cpu/metrics.json (written by
analysis.report_tables and src.evaluate); figures from analysis/figures/poster_*.png (analysis.plot_figures --poster).
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'poster' / 'SoE_Template_Poster3.pptx'
OUT = ROOT / 'poster' / 'jbarner_poster.pptx'
FIG = ROOT / 'analysis' / 'figures'

N = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', (ROOT / 'report/tables/numbers.tex').read_text()))
M = json.loads((ROOT / 'experiments/cpu/metrics.json').read_text())

COLS = (0.7, 16.46, 32.22)          # column panel left edges (template), width 15.1
PAD, W = 0.47, 14.15                # inner text inset and width
TOP, BOTTOM = 6.36, 35.1
BODY, SMALL = 30, 24       # pt
GRAY_FILL = RGBColor(0xF2, 0xF2, 0xF2)
INK = RGBColor(0x0B, 0x0B, 0x0B)


# ---------------------------------------------------------------- template surgery
def strip_template(prs):
    """Drop slides 1 and 3; on the poster slide keep only the frame."""
    ids = prs.slides._sldIdLst
    for sld in [s for i, s in enumerate(ids) if i != 1]:
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)
    slide = prs.slides[0]
    keep = {'Rectangle 31', 'Title 1', 'Picture 9'}
    header = None
    for sh in list(slide.shapes):
        if sh.name == 'Group 23':
            header = sh
        if sh.name not in keep and sh is not header:
            sh._element.getparent().remove(sh._element)
    return slide, header


def add_header(slide, proto, col, y, text):
    el = copy.deepcopy(proto._element)
    slide.shapes._spTree.append(el)
    g = slide.shapes[-1]
    g.left, g.top = Inches(COLS[col] + (proto.left - Inches(COLS[0])) / 914400), Inches(y)
    tb = [s for s in g.shapes if s.has_text_frame][0]
    tb.text_frame.paragraphs[0].runs[0].text = text
    for r in tb.text_frame.paragraphs[0].runs[1:]:
        r._r.getparent().remove(r._r)
    g.name = f'Header {text.title()}'
    return y + 1.15


# ---------------------------------------------------------------- text helpers
def runs(p, text, size, color=None, bold_all=False):
    """'**bold** plain' markup -> runs."""
    for i, part in enumerate(re.split(r'\*\*', text)):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        r.font.size = Pt(size)
        r.font.bold = bold_all or i % 2 == 1
        if isinstance(color, RGBColor):
            r.font.color.rgb = color
        elif color is not None:
            r.font.color.theme_color = color


def bullet(p, size):
    pPr = p._p.get_or_add_pPr()
    pPr.set('marL', str(int(Inches(0.42))))
    pPr.set('indent', str(-int(Inches(0.42))))
    clr = pPr.makeelement(qn('a:buClr'), {})
    clr.append(clr.makeelement(qn('a:schemeClr'), {'val': 'accent1'}))
    pPr.append(clr)
    pPr.append(pPr.makeelement(qn('a:buFont'), {'typeface': 'Arial'}))
    pPr.append(pPr.makeelement(qn('a:buChar'), {'char': '•'}))


def est_h(paras, w, size, after):
    """Rough rendered height (in) of paragraphs: Arial averages ~0.5 em per character."""
    lines = 0
    for t in paras:
        ind = 0.42 if t.startswith('- ') else 0
        per = (w - 0.16 - ind) * 72 / (0.48 * size)
        lines += -(-len(t.replace('**', '')) // int(per))
    return lines * size * 1.2 / 72 + len(paras) * after / 72 + 0.1


def textbox(slide, x, y, w, h, paras, size=BODY, name=None, after=10, align=None, anchor=None, color=None):
    """paras: list of str ('- ' prefix = bullet). h=None: estimated; the box's bottom is tb.bottom_in."""
    h = h or est_h(paras, w, size, after)
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name or f'Text {len(slide.shapes)}'
    tf = tb.text_frame
    tf.word_wrap = True
    for side in ('left', 'right'):
        setattr(tf, f'margin_{side}', Inches(0.08))
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    if anchor:
        tf.vertical_anchor = anchor
    for i, t in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if t.startswith('- '):
            bullet(p, size)
            t = t[2:]
        p.space_after = Pt(after)
        if align:
            p.alignment = align
        runs(p, t, size, color)
    tb.bottom_in = y + h
    return tb


def box(slide, x, y, w, h, paras, fill='accent', size=SMALL, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = name or f'Box {len(slide.shapes)}'
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.08
    sh.shadow.inherit = False
    if fill == 'accent':
        sh.fill.solid()
        sh.fill.fore_color.theme_color = MSO_THEME_COLOR.ACCENT_1
        sh.line.fill.background()
        color = MSO_THEME_COLOR.BACKGROUND_1
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = GRAY_FILL
        sh.line.color.theme_color = MSO_THEME_COLOR.ACCENT_1
        sh.line.width = Pt(2)
        color = INK
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for side in ('left', 'right', 'top', 'bottom'):
        setattr(tf, f'margin_{side}', Inches(0.1))
    for i, t in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(4)
        sz = size + 4 if i == 0 else size
        runs(p, t, sz, color, bold_all=(i == 0))
    return sh


def arrow(slide, x1, y1, x2, y2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.width = Pt(4)
    c.line.color.theme_color = MSO_THEME_COLOR.TEXT_1
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'}))
    c.name = f'Arrow {len(slide.shapes)}'
    return c


def picture(slide, path, x, y, w, alt):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    pic._element.nvPicPr.cNvPr.set('descr', alt)
    pic.name = path.stem
    return y + pic.height / 914400


def stat(slide, x, y, w, value, label, name):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(2.3))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    runs(p, value, 66, MSO_THEME_COLOR.ACCENT_1, bold_all=True)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    runs(p2, label, SMALL)
    return tb


def table(slide, x, y, w, rows, col_w, size=SMALL, bold_row=None, name='Task table'):
    nr, nc = len(rows), len(rows[0])
    rh = 0.52
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(rh * nr))
    gt.name = name
    t = gt.table
    tblPr = t._tbl.tblPr
    tblPr.set('bandRow', '0')
    tblPr.set('firstRow', '1')
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rh)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.theme_color = MSO_THEME_COLOR.ACCENT_1
                runs(p, val, size, MSO_THEME_COLOR.BACKGROUND_1, bold_all=True)
            else:
                cell.fill.fore_color.rgb = GRAY_FILL if i == bold_row else RGBColor(0xFF, 0xFF, 0xFF)
                runs(p, val, size, INK, bold_all=(i == bold_row))
    return y + rh * nr


# ---------------------------------------------------------------- content
def title(slide):
    tb = [s for s in slide.shapes if s.name == 'Title 1'][0]
    paras = tb.text_frame.paragraphs
    lines = ['Calibrated Confidence for Edge Traversability',
             'Evidential Fusion of Camera, LiDAR and a Stale Map',
             'Jeff Barner · ECE 532 Multimodal Agentic Learning for Sensing Systems, Fall 2026',
             'School of Engineering, Rutgers University–New Brunswick']
    sizes = [72, 60, 36, 36]
    targets = [paras[0].runs[0], paras[1].runs[0], paras[2].runs[0], paras[2].runs[1]]   # para 3 has a line break
    for r, text, sz in zip(targets, lines, sizes):
        r.text = text
        r.font.size = Pt(sz)
    tb.text_frame._bodyPr.remove(tb.text_frame._bodyPr.find(qn('a:normAutofit')))


GAP = 0.3    # space above a section header


def column1(slide, H):
    x = COLS[0] + PAD
    y = add_header(slide, H, 0, TOP, 'MOTIVATION')
    y = textbox(slide, x, y, W, None, [
        '**Task.** A wheeled delivery robot follows a mapped route over campus walkways. Map labels for stairs '
        'and curbs may be stale. Before each edge it must decide: **traverse, look closer, reroute,** or '
        '**ask a person.**',
        '**Why not a confidence threshold?** In A2, a fixed softmax threshold became unsafe under shift '
        '(ECE 0.05 → 0.20; acted on 51% of cases at 27% risk).',
        '**Goal.** Fuse camera, LiDAR and the map into a calibrated **belief + uncertainty** per edge, and gate '
        'on it fail-closed.',
    ], size=32, name='Motivation text').bottom_in
    y = add_header(slide, H, 0, y + 0.9, 'PIPELINE')
    y = pipeline(slide, x, y + 0.2)
    y = add_header(slide, H, 0, y + 0.9 + 0.2, 'DATA & PROTOCOL')
    for i, (v, lab) in enumerate([(N['NEdges'], 'route edges'), (N['NHaz'], 'hazard edges\n(stairs or curb)'),
                                  (f"{int(N['NRows']) / 1000:.1f}k", 'edge–frame rows')]):
        stat(slide, x + i * W / 3, y, W / 3, v, lab, f'Stat {lab.split()[0]}')
    textbox(slide, x, y + 3.0, W, None, [
        '- **GND dataset**, UMD map 3: two Jackal drives (north + south) pooled into one edge graph; labels '
        'from the GND traversability map',
        '- 5-fold **location** cross-validation × 5 seeds; frozen features (DINOv2, LiDAR step histogram, '
        'OSM tag + label age)',
        '- **Injections:** stale map (hazard → walkway), adversarial (stale map + flat-sidewalk camera), '
        'missing LiDAR',
        '- **Policies:** B0 map only · B2 veto if any view objects · B3a gate on TMC · B3b gate on the proposed '
        'fusion',
    ], size=32, name='Data text')


def pipeline(slide, x, y):
    srcs = [('Camera', 'DINOv2 ViT-S/14'), ('LiDAR', 'step-height histogram'), ('Map', 'OSM tag + label age')]
    bw, bh, gap, ag = 4.0, 2.55, 0.35, 0.45
    for i, (a, b) in enumerate(srcs):
        box(slide, x, y + i * (bh + gap), bw, bh, [a, b], fill='gray', name=f'Source {a}', size=24)
    total = 3 * bh + 2 * gap
    mid = y + total / 2
    stages = [('Evidential heads', 'one Dirichlet opinion per view'),
              ('Fusion', 'age discount', 'Yager rule', 'accumulate over the approach'),
              ('Gate', 'risk tiers', 'C1 step', 'C2 conflict', 'conformal τ')]
    sw, sx = (W - bw - 3 * ag) / 3, x + bw + ag
    for i in range(3):
        arrow(slide, x + bw, y + i * (bh + gap) + bh / 2, sx, mid)
    for i, st in enumerate(stages):
        bx = sx + i * (sw + ag)
        box(slide, bx, y + 0.6, sw, total - 1.2, list(st), name=f'Stage {st[0]}', size=24)
        if i < 2:
            arrow(slide, bx + sw, mid, bx + sw + ag, mid)
    return y + total


def column2(slide, H):
    x = COLS[1] + PAD
    y = add_header(slide, H, 1, TOP, 'METHOD')
    y = textbox(slide, x, y, W, None, [
        '- **Per-view opinions.** Small evidential heads turn each frozen feature into Dirichlet evidence: '
        'belief in traversable / hazard plus uncertainty **u**.',
        '- **Map as a discounted view.** b′ = r·b,  u′ = 1 − r(1 − u),  r = r_max·e^(−age/τ). An old label adds '
        'uncertainty, never hazard belief.',
        '- **Yager combination** keeps view conflict as uncertainty (TMC’s Dempster rule renormalizes it away).',
        '- **Temporal accumulation** over approach frames.',
    ], name='Method text').bottom_in
    y = add_header(slide, H, 1, y + GAP, 'FAIL-CLOSED GATE')
    tiles = [('Act', 'traversable belief ≥ τ(tier), u low'), ('Defer', 'take the next, closer frame'),
             ('Repair', 'hazard belief high or C1 fails: reroute'), ('Handoff', 'no admissible route: ask operator')]
    tw = (W - 3 * 0.3) / 4
    for i, (a, b) in enumerate(tiles):
        box(slide, x + i * (tw + 0.3), y + 0.1, tw, 3.6, [a, b], name=f'Gate {a}', size=24)
    y = textbox(slide, x, y + 3.9, W, None, [
        'Tiers from OSM context (T0 walkway, T1 near road, T2 near steps); τ set by conformal calibration. '
        'Checkers: **C1** RANSAC step height, **C2** view conflict.'], size=26, name='Gate text').bottom_in
    y = add_header(slide, H, 1, y + GAP, 'TASK PERFORMANCE')
    t = M['task']
    rows = [['Method', 'ECE ↓', 'AUROC', 'stairs', 'curb', 'adv. AUROC']]
    for key, lab in [('map_only', 'Map prior'), ('late', 'Late fusion'), ('tmc', 'TMC'),
                     ('tmc_cal', 'TMC, calibrated'), ('proposed', 'Proposed')]:
        c, a = t['none'][key], t['adversarial'][key]
        rows.append([lab] + [f"{v:.3f}" for v in (c['ece']['mean'], c['auroc']['mean'], c['auroc_stairs']['mean'],
                                                   c['auroc_curb']['mean'], a['auroc']['mean'])])
    y = table(slide, x, y + 0.05, W, rows, [3.75, 1.95, 2.0, 1.95, 1.9, 2.6], size=24, bold_row=5)
    y = textbox(slide, x, y + 0.05, W, None, ['Hazard AUROC on clean rows, overall and by kind; mean of 5 seeds.'],
                size=20, name='Table caption').bottom_in
    rest = BOTTOM - y - 0.3
    fw = min(W, rest * 7.0 / 4.0)
    picture(slide, FIG / 'poster_reliability.png', x + (W - fw) / 2, y + 0.15, fw,
            'Reliability diagrams, clean and stale map: proposed and calibrated TMC lie near the diagonal; '
            'TMC is overconfident.')


def column3(slide, H):
    x = COLS[2] + PAD
    y = add_header(slide, H, 2, TOP, 'RESULTS: FALSE ADMISSION')
    for i, (v, lab) in enumerate([(f"{N['FAProposedStale']} vs {N['FATMCCalStale']}", 'stale map'),
                                  (f"{N['FAProposedAdv']} vs {N['FATMCCalAdv']}", 'adversarial')]):
        stat(slide, x + i * W / 2, y, W / 2, v, f'hazard edges admitted, {lab}\n(proposed vs calibrated TMC, of {N["NHazSeeds"]})',
             f'Stat FA {lab}')
    y = picture(slide, FIG / 'poster_policy_frontier.png', x, y + 3.0, W,
                'False admission against unnecessary rejection for each gate policy under stale map and '
                'adversarial conditions; the proposed gate has the lowest false admission among the main methods.')
    y = textbox(slide, x, y, W, None, [
        f'- **Routes** (200 simulated, adversarial): route false admission **{N["RouteFAProposedAdv"]}** '
        f'proposed vs **{N["RouteFATMCCalAdv"]}** calibrated TMC',
        f'- **Cost:** unnecessary rejection stays high (0.67–0.84); {int(float(N["RouteHandoff"]) * 100)}% of '
        'routes need an operator',
    ], name='Route text').bottom_in
    y = add_header(slide, H, 2, y + 0.25, 'WHY THIS DECISION? (A3)')
    box(slide, x, y + 0.05, W, 2.9, [
        'Edge 246: stairs, stale map says “walkway”',
        'Rejected (repair) because of **{LiDAR}**: had LiDAR reported the edge clear, the gate would have '
        'admitted it. C2 flagged the conflict.'], fill='gray', size=24, name='A3 example',
        shape=MSO_SHAPE.RECTANGLE)
    y = textbox(slide, x, y + 3.1, W, None, [
        'Smallest counterfactual source sets that flip each decision. The **map** is the most common blocker '
        '(74% of clean rejections); C2 is never decisive alone.'], size=28, name='A3 text').bottom_in
    y = add_header(slide, H, 2, y + 0.25, 'LIMITATIONS')
    y = textbox(slide, x, y, W, None, [
        '- C1 is weak: fails on 11% of hazard vs 9% of traversable rows',
        '- One campus; Georgetown held out as future work',
        '- Calibrated TMC is the better classifier (ECE, AUROC); the gain is in the gate',
        '- Stale-map gap to calibrated TMC is within overlapping intervals',
    ], size=28, name='Limitations', after=4).bottom_in
    y = add_header(slide, H, 2, y + 0.25, 'REFERENCES')
    textbox(slide, x, y, W, None, [
        'Han et al., Trusted multi-view classification with dynamic evidential fusion, TPAMI 2023 · '
        'Liang et al., GND: Global Navigation Dataset, ICRA 2025 · Yager, On the Dempster-Shafer framework '
        'and new combination rules, Inf. Sci. 1987 · Lambert & Hays, Trust, but verify, NeurIPS D&B 2021'],
        size=22, name='References')


def main():
    prs = Presentation(str(TEMPLATE))
    slide, H = strip_template(prs)
    title(slide)
    column1(slide, H)
    column2(slide, H)
    column3(slide, H)
    H._element.getparent().remove(H._element)
    prs.save(str(OUT))
    print('wrote', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
