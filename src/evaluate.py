"""Evaluator: task performance and policy behaviour, reported separately (RFP section 8).

  python -m src.evaluate --config config/cpu.yaml --device cpu

Runs src.run for the config if <out>/results.json is missing or older than the cache, then aggregates over
seeds (mean, std) into <out>/metrics.json and <out>/tables.md, and adds the evaluator's own runtime and peak
memory to <out>/compute.json under "evaluate".
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from src.data import ROOT
from src.metrics import COVERAGE
from src.run import peak_rss_mb, run

M_COVERAGE = COVERAGE.tolist()

TASK_KEYS = ['ece', 'nll', 'auroc', 'auroc_stairs', 'auroc_curb', 'hazard_f1', 'aurc', 'stale_auroc_conflict',
             'stale_auroc_u']
POLICY_KEYS = ['false_admission', 'unnecessary_rejection', 'rejected_by_exhaustion', 'act_rate', 'mean_frames_used',
               'median_decision_range_m', 'failure_detection', 'flipped_flagged_by_c2', 'invariant_violations',
               'checker_coverage', 'unnecessary_deferral']
ROUTE_KEYS = ['repair_success', 'false_admission', 'handoff', 'assists_per_route', 'repairs_per_route', 'detour',
              'failed', 'i2_violations']


def agg(values):
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return None
    return dict(mean=float(np.mean(v)), std=float(np.std(v)), n=len(v))


def aggregate(results):
    seeds = list(results['seeds'].values())
    task, policy = {}, {}
    for cond in seeds[0]['task']:
        task[cond] = {m: {k: agg([s['task'][cond][m].get(k) for s in seeds]) for k in TASK_KEYS
                          if any(k in s['task'][cond][m] for s in seeds)}
                      for m in seeds[0]['task'][cond]}
        policy[cond] = {p: {k: agg([s['policy'][cond][p].get(k) for s in seeds]) for k in POLICY_KEYS
                            if any(k in s['policy'][cond][p] for s in seeds)}
                        for p in seeds[0]['policy'][cond]}
    # curves: risk-coverage averaged over seeds; reliability bins pooled over seeds (count-weighted)
    for cond in task:
        for m in task[cond]:
            rc = [s['task'][cond][m]['risk_coverage'] for s in seeds if 'risk_coverage' in s['task'][cond][m]]
            if rc:
                task[cond][m]['risk_coverage'] = dict(coverage=M_COVERAGE, risk=np.mean(rc, 0).tolist())
            rel = [s['task'][cond][m]['reliability'] for s in seeds if 'reliability' in s['task'][cond][m]]
            if rel:
                bins = []
                for b in range(len(rel[0])):
                    n = sum(r[b]['count'] for r in rel)
                    bins.append(dict(count=n, confidence=sum(r[b]['count'] * (r[b]['confidence'] or 0) for r in rel) / n
                                     if n else None,
                                     accuracy=sum(r[b]['count'] * (r[b]['accuracy'] or 0) for r in rel) / n if n else None))
                task[cond][m]['reliability'] = bins
    # pooled false admission over seeds with its Wilson interval (edges x seeds)
    from src.metrics import wilson
    for cond in policy:
        for p in policy[cond]:
            k = sum(s['policy'][cond][p]['false_admission_k'] for s in seeds)
            n = sum(s['policy'][cond][p]['hazard_edges'] for s in seeds)
            policy[cond][p]['false_admission_pooled'] = dict(k=k, n=n, wilson95=wilson(k, n))
    route = {}
    for cond in seeds[0].get('route', {}):
        r0 = seeds[0]['route'][cond]
        route[cond] = dict(stale_pairs=r0['stale_pairs'], policies={
            p: {sub: {k: agg([s['route'][cond]['policies'][p][sub].get(k) for s in seeds]) for k in ROUTE_KEYS}
                for sub in ('all', 'stale') if r0['policies'][p][sub]}
            for p in r0['policies']})
    return task, policy, route


def fmt(a, digits=3):
    if a is None:
        return '-'
    return f'{a["mean"]:.{digits}f}' + (f' ± {a["std"]:.{digits}f}' if a['n'] > 1 else '')


def tables(task, policy, results, route=None):
    lines = ['## Task performance (test rows; mean ± std over seeds)', '']
    for cond, methods in task.items():
        lines += [f'**Condition: {cond}**', '', '| method | ECE | NLL | AUROC | AUROC stairs | AUROC curb | hazard F1 | '
                  'AURC | stale AUROC (K) | stale AUROC (u) |', '|---|---|---|---|---|---|---|---|---|---|']
        for m, r in methods.items():
            lines.append(f'| {m} | {fmt(r.get("ece"))} | {fmt(r.get("nll"))} | {fmt(r.get("auroc"))} | '
                         f'{fmt(r.get("auroc_stairs"))} | {fmt(r.get("auroc_curb"))} | {fmt(r.get("hazard_f1"))} | '
                         f'{fmt(r.get("aurc"))} | {fmt(r.get("stale_auroc_conflict"))} | {fmt(r.get("stale_auroc_u"))} |')
        lines.append('')
    lines += ['## Policy behaviour (test edges; mean ± std over seeds)', '']
    for cond, pols in policy.items():
        lines += [f'**Condition: {cond}**', '',
                  '| policy | false admission | pooled FA [Wilson 95%] | unnecessary rejection | (by exhaustion) | '
                  'unnecessary deferral | act rate | frames used | decision range m | checker coverage | '
                  'failure detection | flagged by C2 | I1 violations |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for p, r in pols.items():
            fa = r['false_admission_pooled']
            lines.append(f'| {p} | {fmt(r.get("false_admission"))} | {fa["k"]}/{fa["n"]} '
                         f'[{fa["wilson95"][0]:.3f}, {fa["wilson95"][1]:.3f}] | '
                         f'{fmt(r.get("unnecessary_rejection"))} | {fmt(r.get("rejected_by_exhaustion"))} | '
                         f'{fmt(r.get("unnecessary_deferral"))} | '
                         f'{fmt(r.get("act_rate"))} | {fmt(r.get("mean_frames_used"), 2)} | '
                         f'{fmt(r.get("median_decision_range_m"), 1)} | {fmt(r.get("checker_coverage"))} | '
                         f'{fmt(r.get("failure_detection"))} | '
                         f'{fmt(r.get("flipped_flagged_by_c2"))} | {fmt(r.get("invariant_violations"), 0)} |')
        lines.append('')
    attr = next(iter(results['seeds'].values())).get('attribution')
    if attr:
        lines += ['## A3 attribution (receipt policy, seed 0)', '',
                  'Share of decisions whose minimal flipping source set contains each source. Admitted edges: the view '
                  'is removed (masked inside the fusion). Not-admitted edges: the source reports the edge clear (view: '
                  'confident traversable evidence; map: fresh walkway label; C1/C2: waived). "none": no intervention '
                  'flips the decision. Counterfactual through the model, not physical causation.', '',
                  '| condition | decisions | n | camera | lidar | map | C1 | C2 | single source | none | consistent |',
                  '|---|---|---|---|---|---|---|---|---|---|---|']
        for cond, a in attr.items():
            for part in ('not_admitted', 'admitted', 'false_admission'):
                r = a[part]
                if not r.get('n'):
                    continue
                cells = ' | '.join(f'{r[k]:.2f}' for k in ('camera', 'lidar', 'map', 'C1', 'C2', 'single_source', 'none'))
                lines.append(f'| {cond} | {part.replace("_", " ")} | {r["n"]} | {cells} | {a["consistent"]} |')
        lines.append('')
    if route:
        rs = results.get('route_setup', {})
        lines += ['## Route behaviour (simulated routes; mean ± std over seeds)', '',
                  f'Graph: {rs.get("edges")} scored edges, {rs.get("nodes")} nodes, {rs.get("arcs")} arcs '
                  f'({rs.get("excluded_unscored_edges")} edges without frames excluded, fail closed). '
                  f'{rs.get("pairs")} start-goal pairs >= {rs.get("min_dist_m")} m apart in the largest '
                  'GND-traversable component. Stale route: the initial map plan crosses a GND hazard edge. '
                  'Handoff: no admissible route remained and the (simulated, always correct) operator was asked.', '']
        for cond, rc in route.items():
            lines += [f'**Condition: {cond}** ({rc["stale_pairs"]} stale routes)', '',
                      '| policy | repair success | route false admission | stale-route false admission | handoff | '
                      'operator assists / route | repairs / route | detour | failed | I2 violations |',
                      '|---|---|---|---|---|---|---|---|---|---|']
            for p, r in rc['policies'].items():
                a, st = r['all'], r.get('stale', {})
                lines.append(f'| {p} | {fmt(a.get("repair_success"))} | {fmt(a.get("false_admission"))} | '
                             f'{fmt(st.get("false_admission"))} | {fmt(a.get("handoff"))} | '
                             f'{fmt(a.get("assists_per_route"), 1)} | {fmt(a.get("repairs_per_route"), 1)} | '
                             f'{fmt(a.get("detour"), 2)} | {fmt(a.get("failed"))} | {fmt(a.get("i2_violations"), 0)} |')
            lines.append('')
    c1 = results['c1']
    lines += ['## Checker C1 on test rows', '',
              f'resolved {c1["resolved"]:.3f} (within 5 m: {c1["resolved_within_5m"]}); '
              f'FAIL rate on hazard rows {c1["hazard"]["fail"]}, on traversable rows {c1["traversable"]["fail"]}', '']
    counts = results.get('counts', {})
    folds = counts.get('folds', {})
    lines += [f'## Evaluation protocol: {results.get("protocol", "fixed_split")}', '']
    if 'scored' in counts:
        sc = counts['scored']
        lines += [f'Scored: {sc["edges"]} edges ({sc["hazard_edges"]} hazard), {sc["rows"]} rows; every scored edge is '
                  'a test edge in exactly one fold. Metrics are pooled over folds, then mean ± std over seeds.', '']
    g = next(iter(results['seeds'].values()))['gate']
    gated = sorted({m for gi in g.values() for m, v in gi.items() if isinstance(v, dict) and 'tau' in v})
    lines += ['| fold | test edges (hazard) | cal hazard edges | train edges | buffer-dropped | min certifiable alpha | '
              + ' | '.join(f'tau / kappa {m}' for m in gated) + ' |', '|---' * (6 + len(gated)) + '|']
    for name, info in folds.items():
        gi = g.get(name, {})
        if 'test' not in info:
            continue
        alpha = next((v['min_certifiable_alpha'] for v in gi.values() if isinstance(v, dict) and 'tau' in v), None)
        cells = [f'{gi[m]["tau"]:.4f} / ' + (f'{gi[m]["kappa"]:.3f}' if 'kappa' in gi[m] else 'fixed') for m in gated]
        lines.append(f'| {name} | {info["test"]["edges"]} ({info["test"]["hazard_edges"]}) | '
                     f'{info["cal"]["hazard_edges"]} | {info["train"]["edges"]} | {info.get("buffer_dropped_edges", 0)} | '
                     f'{"-" if alpha is None else f"{alpha:.3f}"} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Fitted post-hoc parameters per fold (seed 0): `'
              + json.dumps({f: gi.get('posthoc', {}) for f, gi in g.items()}) + '`', '']
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--rerun', action='store_true', help='always rerun src.run first')
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    out = ROOT / cfg['out']
    res_path = out / 'results.json'
    cache = ROOT / cfg['data']['cache_dir'] / 'features.npz'
    if args.rerun or not res_path.exists() or res_path.stat().st_mtime < cache.stat().st_mtime:
        run(cfg, args.config, args.device)
    results = json.loads(res_path.read_text())
    copy_to = cfg.get('receipt_copy', 'experiments/receipt.json')    # validated by the reproduction gate
    if copy_to:
        shutil.copyfile(out / 'receipt.json', ROOT / copy_to)
    task, policy, route = aggregate(results)
    (out / 'metrics.json').write_text(json.dumps(dict(task=task, policy=policy, route=route, c1=results['c1'],
                                                      counts=results['counts'],
                                                      route_setup=results.get('route_setup')), indent=1))
    md = tables(task, policy, results, route)
    (out / 'tables.md').write_text(md + '\n')
    compute_path = out / 'compute.json'
    compute = json.loads(compute_path.read_text()) if compute_path.exists() else {}
    compute['evaluate'] = dict(wall_s=time.time() - t0, peak_rss_mb=peak_rss_mb())
    compute_path.write_text(json.dumps(compute, indent=1))
    print(md)


if __name__ == '__main__':
    main()
