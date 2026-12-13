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
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'poster' / 'SoE_Template_Poster3.pptx'
OUT = ROOT / 'poster' / 'jbarner_poster.pptx'
FIG = ROOT / 'analysis' / 'figures'
LOGO = ROOT / 'poster' / 'logo' / 'RNBSEDECE_H_WHITE'   # Rutgers SoE ECE horizontal signature, white (.svg + .png)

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


def replace_logo(slide):
    """Swap the template's SoE logo (a 586 px PNG, ~48 dpi at print size) for the ECE department signature.

    Embedded as SVG (vector, prints at any size) with the PNG as the fallback for viewers without SVG support,
    the same way the template embeds its icons. Fits the template logo's width, centred on its old position."""
    old = [s for s in slide.shapes if s.name == 'Picture 9'][0]
    x, y, w, h = old.left, old.top, old.width, old.height
    old._element.getparent().remove(old._element)
    pic = slide.shapes.add_picture(str(LOGO.with_suffix('.png')), x, y, width=w)
    pic.top = y + (h - pic.height) // 2
    pic.name = 'ECE logo'
    pic._element.nvPicPr.cNvPr.set('descr', 'Rutgers–New Brunswick School of Engineering, Electrical and Computer '
                                            'Engineering')
    svg = Part(PackURI('/ppt/media/ece_logo.svg'), 'image/svg+xml', slide.part.package,
               LOGO.with_suffix('.svg').read_bytes())
    rid = slide.part.relate_to(svg, RT.IMAGE)
    blip = pic._element.find('.//' + qn('a:blip'))
    ext_lst = blip.makeelement(qn('a:extLst'), {})
    ext = ext_lst.makeelement(qn('a:ext'), {'uri': '{96DAC541-7B7A-43D3-8B79-37D633B846F1}'})
    asvg = 'http://schemas.microsoft.com/office/drawing/2016/SVG/main'
    svg_blip = ext.makeelement(f'{{{asvg}}}svgBlip', {qn('r:embed'): rid}, nsmap={'asvg': asvg})
    ext.append(svg_blip)
    ext_lst.append(ext)
    blip.append(ext_lst)


# ---------------------------------------------------------------- text helpers
def runs(p, text, size, color=None, bold_all=False):
    """'**bold** plain^{1}' markup -> runs; ^{n} is a superscript reference number."""
    for i, part in enumerate(re.split(r'\*\*', text)):
        for j, piece in enumerate(re.split(r'\^\{([^}]*)\}', part)):
            if not piece:
                continue
            r = p.add_run()
            r.text = piece
            r.font.size = Pt(size)
            r.font.bold = bold_all or i % 2 == 1
            if j % 2 == 1:
                r.font._rPr.set('baseline', '30000')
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


def box(slide, x, y, w, h, paras, fill='accent', size=SMALL, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        align=PP_ALIGN.CENTER):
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
        p.alignment = PP_ALIGN.CENTER if i == 0 else align
        p.space_after = Pt(4)
        sz = size + 4 if i == 0 else size
        runs(p, t, sz, color, bold_all=(i == 0))
    sh.bottom_in = y + h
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

# Reference numbers follow first use in reading order (column 1 top to column 3 bottom).
REFS = [
    'Guo et al., On calibration of modern neural networks, ICML 2017',
    'Oquab et al., DINOv2: Learning robust visual features without supervision, TMLR 2024',
    'Yager, On the Dempster-Shafer framework and new combination rules, Inf. Sci. 1987',
    'Angelopoulos & Bates, A gentle introduction to conformal prediction, arXiv 2021',
    'Han et al., Trusted multi-view classification with dynamic evidential fusion, TPAMI 2023',
    'Liang et al., GND: Global Navigation Dataset, ICRA 2025',
    'Lambert & Hays, Trust, but verify: cross-modality fusion for HD map change detection, NeurIPS D&B 2021',
]


def column1(slide, H):
    x = COLS[0] + PAD
    y = add_header(slide, H, 0, TOP, 'PROBLEM & MOTIVATION')
    y = textbox(slide, x, y, W, None, [
        '**Setting.** A wheeled delivery robot follows a mapped route over campus walkways. The map’s stairs '
        'and curb labels may be out of date.',
        '**Task.** Before each route edge, decide from camera, LiDAR and the map: **traverse, look closer, '
        'reroute,** or **ask an operator.** Admitting a stairs or curb edge is the costly error.',
        '**Why not a confidence threshold?** Softmax confidence is often poorly calibrated^{1}, so a fixed '
        'threshold can act on confident but wrong outputs, and it gives no signal when the views disagree.',
        '**Question.** If the views are fused into a calibrated **belief + uncertainty**, with the map treated '
        'as an aging source, does the robot admit fewer hazards when the map is stale?',
    ], size=32, name='Problem text').bottom_in
    y = add_header(slide, H, 0, y + GAP, 'APPROACH')
    y = approach(slide, x, y + 0.15)
    textbox(slide, x, y + 0.3, W, None, [
        '- **Age discount:** map belief is scaled by r = r_max·e^(−age/τ); an old label adds uncertainty, '
        'never hazard belief.',
        '- **Yager rule**^{3} keeps view conflict as uncertainty; TMC^{5} (Dempster rule) renormalizes it away.',
        '- **Checks:** **C1** LiDAR step height (≥ 5 cm fails; required near roads and steps); **C2** view '
        'conflict.',
    ], size=30, name='Approach text', after=6)


def approach(slide, x, y):
    """Inputs -> fusion -> gate (+ checks) -> decisions, top to bottom."""
    gap, ag = 0.35, 0.9
    bw, bh = (W - 2 * gap) / 3, 2.8
    srcs = [('Camera (RGB)', 'DINOv2 feature^{2}'), ('3D LiDAR', 'step-height histogram'),
            ('Map (OSM)', 'path tag + label age')]
    for i, (a, b) in enumerate(srcs):
        box(slide, x + i * (bw + gap), y, bw, bh, [a, b], fill='gray', name=f'Source {a}', size=26)
    y2 = y + bh + ag
    for i in range(3):
        cx = x + i * (bw + gap) + bw / 2
        arrow(slide, cx, y + bh, cx, y2)
    fh = 2.7
    box(slide, x, y2, W, fh, ['Evidential fusion', 'one opinion per view (belief + uncertainty) → age discount → '
                                   'Yager rule^{3} → accumulate over the approach'], name='Stage fusion', size=26)
    y3 = y2 + fh + ag
    arrow(slide, x + (W - 4.6) / 2, y2 + fh, x + (W - 4.6) / 2, y3)
    gw, gh, cw = W - 4.6, 3.3, 4.1
    box(slide, x, y3, gw, gh, ['Fail-closed gate', 'threshold per risk tier, set by conformal calibration^{4}'],
        name='Stage gate', size=26)
    ch = (gh - 0.3) / 2
    for i, (a, b) in enumerate([('C1 step height', 'LiDAR, RANSAC'), ('C2 conflict', 'between views')]):
        cy = y3 + i * (ch + 0.3)
        box(slide, x + W - cw, cy, cw, ch, [a, b], fill='gray', name=f'Check {a[:2]}', size=22)
        arrow(slide, x + W - cw, cy + ch / 2, x + gw, cy + ch / 2)
    y4 = y3 + gh + ag
    tw, th = (W - 3 * 0.3) / 4, 2.6
    outs = [('Act', 'traverse'), ('Defer', 'take a closer frame'), ('Repair', 'reroute'), ('Handoff', 'ask operator')]
    for i, (a, b) in enumerate(outs):
        tx = x + i * (tw + 0.3)
        arrow(slide, x + gw / 2, y3 + gh, tx + tw / 2, y4)
        box(slide, tx, y4, tw, th, [a, b], fill='gray', name=f'Output {a}', size=24)
    return y4 + th


def column2(slide, H):
    x = COLS[1] + PAD
    y = add_header(slide, H, 1, TOP, 'WHAT WE TESTED')
    for i, (v, lab) in enumerate([(N['NEdges'], 'route edges'), (N['NHaz'], 'hazard edges\n(stairs or curb)'),
                                  (f"{int(N['NRows']) / 1000:.1f}k", 'edge–frame views')]):
        stat(slide, x + i * W / 3, y, W / 3, v, lab, f'Stat {lab.split()[0]}')
    y = textbox(slide, x, y + 2.9, W, None, [
        '- **Data:** GND^{6}, UMD campus, two Jackal drives; ground truth from the GND traversability map',
        '- **Stale map**^{7}: every hazard edge relabeled “walkway”. **Adversarial:** stale map plus '
        'flat-sidewalk camera features on hazard edges',
        '- **Baselines:** map only, veto if any view objects, gate on TMC, gate on **calibrated TMC** (strongest)',
        '- **Measured:** false admission (hazard edges admitted) and unnecessary rejection; 5-fold location '
        'cross-validation × 5 seeds',
    ], size=30, name='Tested text', after=6).bottom_in
    y = add_header(slide, H, 1, y + GAP, 'MAIN RESULT')
    y = textbox(slide, x, y, W, None, [
        '**With a stale or adversarial map, the proposed gate admits about a third as many hazard edges as '
        'calibrated TMC.**'],
        size=34, name='Finding', align=PP_ALIGN.CENTER, color=MSO_THEME_COLOR.ACCENT_1).bottom_in
    for i, (v, lab) in enumerate([(f"{N['FAProposedStale']} vs {N['FATMCCalStale']}", 'stale map'),
                                  (f"{N['FAProposedAdv']} vs {N['FATMCCalAdv']}", 'adversarial')]):
        stat(slide, x + i * W / 2, y, W / 2, v,
             f'hazard edges admitted, {lab}\n(proposed vs calibrated TMC, of {N["NHazSeeds"]})', f'Stat FA {lab}')
    y = picture(slide, FIG / 'poster_policy_frontier.png', x, y + 2.9, W,
                'False admission against unnecessary rejection for each gate policy, stale map and adversarial: '
                'the proposed gate admits the fewest hazard edges at about the same rejection as calibrated TMC.')
    y = textbox(slide, x, y + 0.1, W, None, [
        '**What to notice:** lower is safer. The proposed gate (blue) admits the fewest hazard edges, at about '
        'the same rejection rate as calibrated TMC (green). Bars: Wilson 95% intervals over 430 decisions '
        '(86 hazard edges × 5 seeds). Gray: veto and ablations of the proposed method.',
    ], size=26, name='Frontier caption').bottom_in
    textbox(slide, x, y + 0.3, W, None, [
        f'- **Whole routes** ({N["RoutePairs"]} simulated, adversarial): a hazard is admitted on '
        f'**{N["RouteFAProposedAdv"]}** of routes with the proposed gate vs **{N["RouteFATMCCalAdv"]}** with '
        f'calibrated TMC, but {int(float(N["RouteHandoff"]) * 100)}% of routes still need an operator.'],
        size=30, name='Route text')


def column3(slide, H):
    x = COLS[2] + PAD
    y = add_header(slide, H, 2, TOP, 'CLASSIFIER QUALITY')
    t = M['task']
    rows = [['Method', 'ECE ↓', 'AUROC ↑', 'stairs', 'curb', 'adv.']]
    for key, lab in [('map_only', 'Map prior'), ('late', 'Late fusion'), ('tmc', 'TMC'),
                     ('tmc_cal', 'TMC, calibrated'), ('proposed', 'Proposed')]:
        c, a = t['none'][key], t['adversarial'][key]
        rows.append([lab] + [f"{v:.3f}" for v in (c['ece']['mean'], c['auroc']['mean'], c['auroc_stairs']['mean'],
                                                   c['auroc_curb']['mean'], a['auroc']['mean'])])
    y = table(slide, x, y + 0.05, W, rows, [3.75, 1.95, 2.25, 1.95, 1.9, 2.35], size=24, bold_row=5)
    y = textbox(slide, x, y + 0.1, W, None, [
        '**What to notice:** per-frame hazard classification, clean map. Calibrated TMC is the better '
        'classifier (lower ECE, higher AUROC); the proposed method’s gain is in the gate, not here. AUROC '
        'overall, by hazard kind, and under the adversarial condition; mean of 5 seeds.'],
        size=26, name='Table caption').bottom_in
    y = add_header(slide, H, 2, y + GAP, 'EXAMPLE & FAILURE CASE')
    y = box(slide, x, y + 0.05, W, 4.3, [
        'Edge 246: stairs, stale map says “walkway”',
        'The old label adds mostly uncertainty. LiDAR sees a step and C2 flags the conflict; no frame clears '
        'the threshold, so the gate chooses **Repair** (reroute) at 2.1 m. LiDAR was decisive: had it reported '
        'the edge clear, the gate would have admitted it.'],
        fill='gray', size=26, name='Example', shape=MSO_SHAPE.RECTANGLE, align=PP_ALIGN.LEFT).bottom_in
    y = box(slide, x, y + 0.3, W, 4.3, [
        'Failure: edge 876, a curb, admitted',
        'The stale map also lowered its risk tier to T0, so C1 was not required. All three views read '
        'traversable (b = 0.99, u = 0.01, no conflict) and the gate acted at 0.2 m, although C1 fails on '
        'every frame within 1.6 m. Calibrated TMC admitted it too (seed 0).'],
        fill='gray', size=26, name='Failure', shape=MSO_SHAPE.RECTANGLE, align=PP_ALIGN.LEFT).bottom_in
    y = add_header(slide, H, 2, y + GAP, 'TAKEAWAY & LIMITATION')
    y = textbox(slide, x, y, W, None, [
        '**Takeaway.** Discounting the map by label age and keeping view conflict as uncertainty lets the gate '
        'admit about a third as many hazard edges as calibrated TMC under a stale or adversarial map, at a '
        'similar (high) rejection rate.',
        '**Limitation.** Staleness is injected, on one campus. Under the stale map the two intervals overlap; '
        'only the adversarial gap is clear.',
    ], size=30, name='Takeaway').bottom_in
    y = add_header(slide, H, 2, y + GAP, 'REFERENCES')
    textbox(slide, x, y, W, None, [f'{i}. {r}' for i, r in enumerate(REFS, 1)], size=22, name='References',
            after=0)


def main():
    prs = Presentation(str(TEMPLATE))
    slide, H = strip_template(prs)
    replace_logo(slide)
    title(slide)
    column1(slide, H)
    column2(slide, H)
    column3(slide, H)
    H._element.getparent().remove(H._element)
    prs.save(str(OUT))
    print('wrote', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
