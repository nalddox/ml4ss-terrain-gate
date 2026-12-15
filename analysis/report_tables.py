"""LaTeX tables for the report, generated from <out>/metrics.json, results.json and compute.json (no hand-copied
numbers).

  python -m analysis.report_tables [--out experiments/cpu]

Writes report/tables/{task,policy,routes,attribution,compute}.tex and report/tables/numbers.tex (\\newcommand
macros for numbers quoted in the text).
"""
from __future__ import annotations

import argparse
import json

from src.data import ROOT

TAB = ROOT / 'report' / 'tables'
METHODS = [('map_only', 'Map prior'), ('camera', 'Camera'), ('lidar', 'LiDAR'), ('late', 'Late (avg.)'),
           ('attention', 'Attention'), ('ds_fixed', 'DS, fixed masses'), ('tmc', 'TMC'), ('tmc_cal', 'TMC, calibrated'),
           ('proposed', '\\textbf{Proposed}'), ('proposed_noage', '\\quad $-$age'),
           ('proposed_notemporal', '\\quad $-$temporal'), ('proposed_dempster', '\\quad Dempster')]
POLICIES = [('b0_map', 'Map only'), ('b2_veto', 'Veto'), ('b3_tmc', 'Gate: TMC'), ('b3_tmc_cal', 'Gate: TMC, cal.'),
            ('b3_proposed', '\\textbf{Gate: proposed}'), ('b3_proposed_noage', '\\quad $-$age'),
            ('b3_proposed_notemporal', '\\quad $-$temporal'), ('b3_proposed_dempster', '\\quad Dempster')]
CONDS = [('none', 'Clean'), ('map_flip', 'Stale map'), ('adversarial', 'Adversarial'), ('missing_lidar', 'Missing LiDAR')]


def mean(d, key, digits=3):
    v = d.get(key)
    return '--' if v is None else f'{v["mean"]:.{digits}f}'


def best(cells, lower=True):
    """Bold the best numeric cell in a list of strings."""
    vals = [float(c) if c not in ('--',) else None for c in cells]
    ok = [v for v in vals if v is not None]
    if not ok:
        return cells
    b = min(ok) if lower else max(ok)
    return [f'\\textbf{{{c}}}' if v == b else c for c, v in zip(cells, vals)]


def task_table(task):
    cols = [('none', 'ece', True), ('none', 'auroc', False), ('none', 'auroc_stairs', False), ('none', 'auroc_curb', False),
            ('none', 'aurc', True), ('map_flip', 'ece', True), ('map_flip', 'auroc', False),
            ('map_flip', 'stale_auroc_u', False), ('adversarial', 'auroc', False)]
    grid = [[mean(task[c].get(m, {}), k) for (c, k, _) in cols] for m, _ in METHODS]
    for j, (_, _, lower) in enumerate(cols):            # bold the best per column
        colv = best([row[j] for row in grid], lower)
        for i in range(len(grid)):
            grid[i][j] = colv[i]
    lines = ['\\begin{tabular}{@{}l' + 'c' * len(cols) + '@{}}', '\\toprule',
             ' & \\multicolumn{5}{c}{Clean} & \\multicolumn{3}{c}{Stale map} & Adv. \\\\',
             '\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}\\cmidrule(l){10-10}',
             'Method & ECE$\\downarrow$ & AUROC & stairs & curb & AURC$\\downarrow$ & ECE$\\downarrow$ & AUROC & '
             'stale ($u$) & AUROC \\\\', '\\midrule']
    for (m, name), row in zip(METHODS, grid):
        lines.append(name + ' & ' + ' & '.join(row) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines)


def policy_table(policy):
    lines = ['\\begin{tabular}{@{}l' + 'rr' * len(CONDS) + 'cc@{}}', '\\toprule',
             ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{n}}}' for _, n in CONDS) + ' & \\multicolumn{2}{c}{Clean} \\\\',
             ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(CONDS))) + '\\cmidrule(l){10-11}',
             'Policy & ' + ' & '.join(['FA & UR'] * len(CONDS)) + ' & cov. & range \\\\', '\\midrule']
    for p, name in POLICIES:
        cells = []
        for c, _ in CONDS:
            r = policy[c][p]
            fa = r['false_admission_pooled']
            cells += [f'{fa["k"]}', mean(r, 'unnecessary_rejection', 2)]
        r0 = policy['none'][p]
        cells += [mean(r0, 'checker_coverage', 2), mean(r0, 'median_decision_range_m', 1)]
        lines.append(name + ' & ' + ' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines)


def route_table(route):
    conds = [('none', 'Clean'), ('map_flip', 'Stale map'), ('adversarial', 'Adversarial')]
    keys = [('repair_success', 'succ.', 2), ('false_admission', 'FA', 2), ('assists_per_route', 'asst.', 1)]
    lines = ['\\begin{tabular}{@{}l' + 'ccc' * len(conds) + '@{}}', '\\toprule',
             ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{n}}}' for _, n in conds) + ' \\\\',
             ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(conds))),
             'Policy & ' + ' & '.join([' & '.join(k[1] for k in keys)] * len(conds)) + ' \\\\', '\\midrule']
    for p, name in POLICIES[:5]:
        cells = []
        for c, _ in conds:
            a = route[c]['policies'][p]['all']
            cells += [mean(a, k, d) for k, _, d in keys]
        lines.append(name + ' & ' + ' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines)


def attribution_table(attr):
    cols = ['camera', 'lidar', 'map', 'C1', 'C2', 'none']
    lines = ['\\begin{tabular}{@{}ll' + 'c' * len(cols) + '@{}}', '\\toprule',
             'Condition & decision ($n$) & cam. & LiDAR & map & C1 & C2 & none \\\\',
             '\\midrule']
    for c, name in CONDS:
        if c not in attr:
            continue
        for part, label in (('not_admitted', 'reject'), ('admitted', 'act')):
            r = attr[c][part]
            if not r.get('n'):
                continue
            lines.append(f'{name} & {label} ({r["n"]}) & ' + ' & '.join(f'{r[k]:.2f}' for k in cols) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines)


def numbers(m, res, comp):
    p, rt, t = m['policy'], m['route'], m['task']
    fa = lambda c, q: p[c][q]['false_admission_pooled']
    out = {
        'NEdges': m['counts']['scored']['edges'], 'NHaz': m['counts']['scored']['hazard_edges'],
        'NRows': m['counts']['scored']['rows'], 'NHazSeeds': fa('none', 'b3_proposed')['n'],
        'FAProposedStale': fa('map_flip', 'b3_proposed')['k'], 'FATMCStale': fa('map_flip', 'b3_tmc')['k'],
        'FAProposedAdv': fa('adversarial', 'b3_proposed')['k'], 'FATMCAdv': fa('adversarial', 'b3_tmc')['k'],
        'FAProposedClean': fa('none', 'b3_proposed')['k'], 'FATMCClean': fa('none', 'b3_tmc')['k'],
        'FATMCCalStale': fa('map_flip', 'b3_tmc_cal')['k'], 'FATMCCalAdv': fa('adversarial', 'b3_tmc_cal')['k'],
        'FATMCCalClean': fa('none', 'b3_tmc_cal')['k'],
        'URTMCCalClean': mean(p['none']['b3_tmc_cal'], 'unnecessary_rejection', 2),
        'RouteFATMCCalAdv': mean(rt['adversarial']['policies']['b3_tmc_cal']['all'], 'false_admission', 2),
        'ECETMCCalClean': mean(t['none']['tmc_cal'], 'ece'), 'AUROCTMCCalClean': mean(t['none']['tmc_cal'], 'auroc'),
        'AUROCProposedClean': mean(t['none']['proposed'], 'auroc'),
        'CurbTMCCal': mean(t['none']['tmc_cal'], 'auroc_curb'), 'CurbProposed': mean(t['none']['proposed'], 'auroc_curb'),
        'StairsTMCCal': mean(t['none']['tmc_cal'], 'auroc_stairs'),
        'FAVetoAdv': fa('adversarial', 'b2_veto')['k'],
        'FABZeroClean': f'{fa("none", "b0_map")["k"] / fa("none", "b0_map")["n"]:.2f}',
        'URProposedClean': mean(p['none']['b3_proposed'], 'unnecessary_rejection', 2),
        'URTMCClean': mean(p['none']['b3_tmc'], 'unnecessary_rejection', 2),
        'ExhaustProposedClean': mean(p['none']['b3_proposed'], 'rejected_by_exhaustion', 2),
        'RouteFAProposedAdv': mean(rt['adversarial']['policies']['b3_proposed']['all'], 'false_admission', 2),
        'RouteFATMCAdv': mean(rt['adversarial']['policies']['b3_tmc']['all'], 'false_admission', 2),
        'RouteHandoff': mean(rt['none']['policies']['b3_proposed']['all'], 'handoff', 2),
        'RoutePairs': m['route_setup']['pairs'], 'RouteExcluded': m['route_setup']['excluded_unscored_edges'],
        'RouteNodes': m['route_setup']['nodes'], 'RouteArcs': m['route_setup']['arcs'],
        'StaleRoutesClean': rt['none']['stale_pairs'], 'StaleRoutesFlip': rt['map_flip']['stale_pairs'],
        'Cone': f'{m["c1"]["hazard"]["fail"]:.3f}', 'Ctrav': f'{m["c1"]["traversable"]["fail"]:.3f}',
        'Cresolved': f'{m["c1"]["resolved"]:.2f}', 'CresolvedNear': f'{m["c1"]["resolved_within_5m"]:.2f}',
        'ECEProposedClean': mean(t['none']['proposed'], 'ece'), 'ECETMCClean': mean(t['none']['tmc'], 'ece'),
        'StairsProposed': mean(t['none']['proposed'], 'auroc_stairs'), 'StairsTMC': mean(t['none']['tmc'], 'auroc_stairs'),
        'WallMin': f'{comp["wall_s"] / 60:.1f}', 'PeakGB': f'{comp["peak_rss_mb"] / 1024:.1f}',
        'EvalMin': f'{comp.get("evaluate", {}).get("wall_s", 0) / 60:.1f}',
    }
    alphas = [g[k]['min_certifiable_alpha'] for g in res['seeds']['0']['gate'].values() for k in g
              if isinstance(g[k], dict) and 'min_certifiable_alpha' in g[k]]
    out['AlphaMin'], out['AlphaMax'] = f'{min(alphas):.3f}', f'{max(alphas):.3f}'
    return '\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in out.items())


STAGES = {'load': 'load cache', 'c1': 'C1 checker', 'route': 'routes', 'train': 'training', 'gate': 'gating',
          'evaluate': 'metrics', 'attribution': 'attribution', 'receipt': 'decision records'}


def compute_table(comp):
    rows = [(STAGES.get(k, k), f'{v:.0f}') for k, v in comp['stages_s'].items()]
    lines = ['\\begin{tabular}{@{}lr@{}}', '\\toprule', 'Stage & s \\\\', '\\midrule']
    lines += [f'{k} & {v} \\\\' for k, v in rows]
    lines += ['\\midrule', f'total wall & {comp["wall_s"]:.0f} \\\\',
              f'peak RSS & {comp["peak_rss_mb"] / 1024:.2f}\\,GB \\\\', '\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines)


HASHED = ['data/cache/features.npz', 'data/cache/c1_points.npz', 'data/cache/edges.json', 'config/cpu.yaml',
          'config/smoke.yaml', 'requirements-lock.txt', '{out}/results.json', '{out}/metrics.json', 'experiments/receipt.json']


def hash_table(out_rel):
    import hashlib
    lines = ['\\begin{tabular}{@{}ll@{}}', '\\toprule', 'File & SHA-256 (first 16 hex) \\\\', '\\midrule']
    for f in HASHED:
        f = f.format(out=out_rel)
        h = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16]
        name = f.replace('_', '\\_')
        lines.append(f'\\texttt{{{name}}} & \\texttt{{{h}}} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default='experiments/cpu')
    args = ap.parse_args(argv)
    out = ROOT / args.out
    m = json.loads((out / 'metrics.json').read_text())
    res = json.loads((out / 'results.json').read_text())
    comp = json.loads((out / 'compute.json').read_text())
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / 'task.tex').write_text(task_table(m['task']))
    (TAB / 'policy.tex').write_text(policy_table(m['policy']))
    (TAB / 'routes.tex').write_text(route_table(m['route']))
    (TAB / 'attribution.tex').write_text(attribution_table(res['seeds']['0']['attribution']))
    (TAB / 'compute.tex').write_text(compute_table(comp))
    (TAB / 'numbers.tex').write_text(numbers(m, res, comp) + '\n')
    (TAB / 'hashes.tex').write_text(hash_table(args.out))
    print('wrote', sorted(p.name for p in TAB.glob('*.tex')))


if __name__ == '__main__':
    main()
