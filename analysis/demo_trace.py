"""Per-frame trace of chosen edges for the presentation demo (demo/index.html).

  python -m analysis.demo_trace --edges 720 858 431 --control 204

Retrains the first seed on the location-CV fold(s) holding the chosen edges, exactly as src.run does (same
method list, so the same torch RNG order), and records for every frame of each edge, under each condition:
per-view and fused opinions of TMC, calibrated TMC and the proposed fusion (including the accumulated sensor
opinion and the age-discounted map), conflict, C1 and its corridor height profile, and the gate trace of each
policy. Decisions are checked against <out>/decisions_<cond>.json from the full run. Writes demo/trace.js
(window.TRACE = {...}) and the edges' camera frames to demo/img/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from src import gate as G
from src import run as RUN
from src import temporal as T
from src.checkers import CheckResult, UNRESOLVED, c1_step_height, ransac_plane
from src.data import ROOT, c1_crops_pool, load_edges

DEMO = ROOT / 'demo'
POLICIES = ['b0_map', 'b2_veto', 'b3_tmc', 'b3_tmc_cal', 'b3_proposed']


def r(x, n=3):
    return None if x is None else round(float(x), n)


def proposed_internals(model, x_std, mask, raw, ctx):
    """The steps of ProposedFusion._opinions, kept: per-view sensor opinions, single-frame sensor fusion,
    accumulated sensor opinion, map opinion and the final fused opinion."""
    p = model.params
    ev, sm = T._evidence(model.heads, x_std, mask)
    b, u = T.op_from_ev(ev / np.asarray(p['T'], dtype=np.float64)[None, :, None])
    sb, su = T.fuse_views(b, u, sm, model.rule)
    acc_b, acc_u = T.op_from_ev(T.accumulate(T.ev_from_op(sb, su), ctx['edge'], ctx['range_m'], p['lam'], p['rho']))
    mb, mu = T.map_opinion(raw[2].numpy(), ctx['map_age_y'], model.tags, p['r_max'], p['tau_a'], model.use_age)
    fb, fu, k_map = T.combine(acc_b, acc_u, mb, mu, model.rule)
    return dict(cam=(b[:, 0], u[:, 0]), lidar=(b[:, 1], u[:, 1]), frame=(sb, su), acc=(acc_b, acc_u), map=(mb, mu),
                fused=(fb, fu), k_map=k_map, mask=sm)


def tmc_internals(model, x_std, mask, T_scale=None):
    """Per-view and fused TMC opinions (Dempster); T_scale applies calibrated-TMC temperatures."""
    with torch.no_grad():
        ev, m = model.view_evidence(x_std, mask)
    ev, m = ev.numpy().astype(np.float64), m.numpy()
    if T_scale is not None:
        ev = ev / np.asarray(T_scale)[None, :, None]
    b, u = T.op_from_ev(ev)
    fb, fu = T.fuse_views(b, u, m, 'dempster')
    return dict(views=(b, u), fused=(fb, fu), mask=m)


def c1_profile(points, seed, corridor=0.3, band=0.2, max_pts=300):
    """Along-track position and height above the RANSAC ground of the corridor points (for plotting)."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return []
    xy = p[:, :2] - p[:, :2].mean(0)
    axis = np.linalg.svd(xy, full_matrices=False)[2][0]
    along, cross = p[:, :2] @ axis, p[:, :2] @ np.array([-axis[1], axis[0]])
    keep = np.abs(cross) <= corridor
    p, along = p[keep], along[keep]
    if len(p) < 3:
        return []
    n, d = ransac_plane(p, seed=seed)
    h = p @ n + d
    keep = np.abs(h) <= band
    along, h = along[keep], h[keep]
    if len(h) > max_pts:
        sel = np.random.default_rng(0).choice(len(h), max_pts, replace=False)
        along, h = along[sel], h[sel]
    return [[r(a, 2), r(z, 3)] for a, z in zip(along, h)]


def poses(work, session, to_ref):
    """{slot k: (x, y, yaw)} in the reference (north) SLAM frame."""
    import csv
    out = {}
    rot = np.radians(to_ref['rot_deg']) if to_ref else 0.0
    t = to_ref['t'] if to_ref else [0, 0, 0]
    c, s = np.cos(rot), np.sin(rot)
    with open(ROOT / work / 'frames.csv') as f:
        for row in csv.DictReader(f):
            x, y, yaw = float(row['x']), float(row['y']), float(row['yaw'])
            out[int(row['k'])] = (c * x - s * y + t[0], s * x + c * y + t[1], yaw + rot)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', default='config/cpu.yaml')
    ap.add_argument('--edges', type=int, nargs='+', default=[720])
    ap.add_argument('--control', default='auto', help="a traversable edge id, 'auto' or 'none'")
    ap.add_argument('--conditions', nargs='+', default=['none', 'map_flip', 'adversarial'])
    ap.add_argument('--out', default=str(DEMO), help='output folder (trace.js, img/)')
    ap.add_argument('--all-hazards', action='store_true', help='trace every hazard edge (survey)')
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    torch.set_num_threads(cfg.get('threads', 4))
    seed = cfg['seeds'][0]
    out_run = ROOT / cfg['out']

    pool, folds, scored = RUN.load_data(cfg)
    meta = pool[4]
    test_all = RUN.take(pool, scored)
    local = {int(x): i for i, x in enumerate(scored)}
    yy = test_all[2].numpy()
    edges_s = test_all[3]['edge']
    table = load_edges(cfg['data']['cache_dir'])['edges']
    saved = {c: json.loads((out_run / f'decisions_{c}.json').read_text()) for c in args.conditions}
    attr = {c: json.loads((out_run / f'attribution_{c}.json').read_text())
            for c in args.conditions if (out_run / f'attribution_{c}.json').exists()}

    targets = list(args.edges)
    if args.all_hazards:
        targets = sorted({int(e) for e in np.unique(edges_s[yy == 1])})
    fold_of = {}
    for f in folds:
        for e in np.unique(pool[3]['edge'][f.test]):
            fold_of[int(e)] = f
    if args.control == 'auto':      # a long traversable edge in the first target's fold that the proposed gate admits
        f0 = fold_of[targets[0]].name
        cands = [d['edge'] for d in saved[args.conditions[-1]]['b3_proposed']
                 if d['outcome'] == 'act' and table[d['edge']]['label'] == 0 and fold_of[d['edge']].name == f0
                 and all(sv['b3_proposed'][i]['outcome'] == 'act' for sv in saved.values()
                         for i, dd in enumerate(sv['b3_proposed']) if dd['edge'] == d['edge'])]
        lens = {e: int((edges_s == e).sum()) for e in cands}
        targets.append(max(cands, key=lambda e: (lens[e] >= 12, table[e]['length_m'])))
    elif args.control != 'none':
        targets.append(int(args.control))

    ck = cfg['checkers']['c1_step']
    c1_kw = dict(corridor=ck['corridor_m'], cell=ck['cell_m'], min_cell_pts=ck['min_cell_pts'], band=ck['band_m'])
    target_rows = {e: np.flatnonzero(edges_s == e) for e in targets}
    crops_all = c1_crops_pool(cfg['data']['cache_dir'], test_all[3])
    c1 = [CheckResult(UNRESOLVED, None, 'not a demo row')] * len(yy)
    for rows in target_rows.values():
        for i in rows:
            p = crops_all[i]
            c1[i] = c1_step_height(p, len(p), h_lim=ck['h_lim_m'], n_min=ck['n_min'], seed=cfg['seed'], **c1_kw)

    sess_cfg = cfg['data']['sessions']
    pose = {}
    for si, s in enumerate(sess_cfg):
        to_ref = json.loads((ROOT / s['to_ref']).read_text()) if s.get('to_ref') else None
        pose[si] = poses(s['work'], si, to_ref)

    stride = meta.get('frame_id_stride', 10000)
    (out_dir / 'img').mkdir(parents=True, exist_ok=True)
    result = dict(config=args.config, seed=seed, edges={}, conditions=args.conditions)

    for fold in sorted({fold_of[e].name for e in targets}):
        f = next(ff for ff in folds if ff.name == fold)
        li = np.array([local[int(x)] for x in f.test])
        t = torch.as_tensor(li)
        xtr, mtr, ytr, _ = RUN.take(pool, f.train)
        std = RUN.standardizer(xtr)
        print(f'{fold}: training {len(f.train)} rows (seed {seed}) ...', flush=True)
        models = RUN.train_all((std(xtr), mtr, ytr), meta, cfg, seed)
        xc, mc, yc, cc = RUN.take(pool, f.cal)
        fitted = RUN.fit_posthoc(models, cfg, meta, (std(xc), mc, xc, cc, yc))
        cal_pred = RUN.predict(models, std(xc), mc, xc, cc)
        gcs, ginfo = {}, {}
        for m in ('tmc', 'tmc_cal', 'proposed'):
            gcs[m], ginfo[m] = RUN.gate_config(cfg, cal_pred, (yc, cc), m)
        fold_edges = set(np.unique(edges_s[li]).tolist())
        result.setdefault('folds', {})[fold] = dict(
            gate={m: {k: (r(v, 12) if isinstance(v, float) else v) for k, v in gi.items()} for m, gi in ginfo.items()},
            proposed={k: v for k, v in fitted['proposed'].items() if k != 'clear_ev'},
            tmc_cal_T=fitted['tmc_cal']['T'], tau_u=cfg['gate']['tau_u'], tau_repair=cfg['gate']['tau_repair'],
            beta=cfg['tiers']['escalate_hazard_belief'], h_lim=ck['h_lim_m'], t2_min_frames=ck['t2_min_frames'],
            t2_min_range_gap_m=ck['t2_min_range_gap_m'], c1_fail_min_frames=ck.get('fail_min_frames', 2))

        for cond in args.conditions:
            x, mask, y, ctx, desc = RUN.inject(test_all, cond, meta, cfg, seed)
            xt = [a[t] for a in x]
            ct = {k: a[li] for k, a in ctx.items()}
            mt = mask[t]
            pred = {k: {kk: np.zeros((len(yy),) + vv.shape[1:], vv.dtype) for kk, vv in d.items()}
                    for k, d in RUN.predict(models, std(xt), mt, xt, ct).items()}
            for k, d in RUN.predict(models, std(xt), mt, xt, ct).items():
                for kk, vv in d.items():
                    pred[k][kk][li] = vv
            dec = RUN.run_policies(pred, c1, ctx, yy, x[2].numpy(), meta, gcs, POLICIES, fold_edges)
            dec = {p: {d.edge: d for d in ds} for p, ds in dec.items()}
            prop = proposed_internals(models['proposed'], std(xt), mt, xt, ct)
            tmc = tmc_internals(models['tmc'], std(xt), mt)
            tcal = tmc_internals(models['tmc_cal'].tmc, std(xt), mt, models['tmc_cal'].params['T'])
            lpos = {int(g): j for j, g in enumerate(li)}
            for e in targets:
                if fold_of[e].name != fold:
                    continue
                # the demo reproduces the full run's decisions
                for p in POLICIES:
                    want = next(d for d in saved[cond][p] if d['edge'] == e)
                    got = dec[p][e]
                    assert (got.outcome, got.frames_used) == (want['outcome'], want['frames_used']), \
                        f'edge {e} {cond} {p}: demo {got.outcome}@{got.frames_used} != run {want["outcome"]}@{want["frames_used"]}'
                    assert got.reason == want['reason'], (e, cond, p, got.reason, want['reason'])
                E = result['edges'].setdefault(str(e), dict(
                    edge=e, label=int(table[e]['label']), hazard_kind=table[e]['hazard_kind'], tag=table[e]['tag'],
                    length_m=r(table[e]['length_m'], 1), poly=table[e]['poly'].round(2).tolist(), fold=fold,
                    map_age_y=r(table[e]['map_age_y'], 2), conditions={}, c1_profiles={}))
                frames = []
                # drive-bys: the edge's frames in time order, split where consecutive frames are > 30 s apart;
                # the cache (and the gate) order them by range, so passes interleave
                tt = ctx['t'][target_rows[e]]
                order = np.argsort(tt, kind='stable')
                cut = np.r_[0, np.cumsum(np.diff(tt[order]) > 30)]
                pass_of = np.empty(len(tt), int)
                pass_of[order] = cut
                t_first = float(tt.min())
                E['n_passes'] = int(cut.max()) + 1
                for jj, i in enumerate(target_rows[e]):
                    j = lpos[int(i)]
                    fid = int(ctx['frame'][i])
                    sess, k = int(ctx['session'][i]), fid % stride
                    img = f'img/{sess}_{k:05d}.jpg'
                    if not (out_dir / img).exists():
                        Image.open(ROOT / sess_cfg[sess]['work'] / 'frames' / f'{k:05d}.jpg').save(out_dir / img, quality=80)
                    px, py, yaw = pose[sess].get(k, (None, None, None))
                    tb, tu = tmc['views']
                    cb, cu = tcal['views']
                    frames.append(dict(
                        row=int(i), frame=fid, session=sess, img=img, range_m=r(ctx['range_m'][i], 2),
                        pass_no=int(pass_of[jj]) + 1, t_rel_s=r(float(ctx['t'][i]) - t_first, 1),
                        bearing_deg=r(ctx['bearing_deg'][i], 1), pose=[r(px, 2), r(py, 2), r(yaw, 3)],
                        tier=int(ctx['osm_tier'][i]), map_age_y=r(ctx['map_age_y'][i], 2),
                        mask=[bool(v) for v in mt[j].tolist()],
                        proposed=dict(
                            cam=[r(prop['cam'][0][j, 0]), r(prop['cam'][0][j, 1]), r(prop['cam'][1][j])],
                            lidar=[r(prop['lidar'][0][j, 0]), r(prop['lidar'][0][j, 1]), r(prop['lidar'][1][j])],
                            frame=[r(prop['frame'][0][j, 0]), r(prop['frame'][0][j, 1]), r(prop['frame'][1][j])],
                            acc=[r(prop['acc'][0][j, 0]), r(prop['acc'][0][j, 1]), r(prop['acc'][1][j])],
                            map=[r(prop['map'][0][j, 0]), r(prop['map'][0][j, 1]), r(prop['map'][1][j])],
                            fused=[r(pred['proposed']['b'][i, 0], 9), r(pred['proposed']['b'][i, 1], 9),
                                   r(pred['proposed']['u'][i], 9)],
                            K=r(pred['proposed']['conflict'][i], 9), K_map=r(prop['k_map'][j])),
                        tmc=dict(views=[[r(tb[j, v, 0]), r(tb[j, v, 1]), r(tu[j, v])] for v in range(3)],
                                 fused=[r(pred['tmc']['b'][i, 0], 9), r(pred['tmc']['b'][i, 1], 9),
                                        r(pred['tmc']['u'][i], 9)],
                                 K=r(pred['tmc']['conflict'][i], 9)),
                        tmc_cal=dict(views=[[r(cb[j, v, 0]), r(cb[j, v, 1]), r(cu[j, v])] for v in range(3)],
                                     fused=[r(pred['tmc_cal']['b'][i, 0], 9), r(pred['tmc_cal']['b'][i, 1], 9),
                                            r(pred['tmc_cal']['u'][i], 9)],
                                     K=r(pred['tmc_cal']['conflict'][i], 9)),
                        c1=dict(status=c1[i].status, value=r(c1[i].value, 6), msg=c1[i].message)))
                    if str(i) not in E['c1_profiles']:     # condition-independent: stored once per row
                        E['c1_profiles'][str(i)] = c1_profile(crops_all[i], cfg['seed'], ck['corridor_m'], ck['band_m'])
                    assert abs(prop['fused'][0][j, 0] - pred['proposed']['b'][i, 0]) < 1e-6
                pol = {}
                for p in POLICIES:
                    d = dec[p][e]
                    pol[p] = dict(outcome=d.outcome, reason=d.reason, frames_used=d.frames_used,
                                  tier_initial=d.tier_initial, tier_final=d.tier_final,
                                  obligations=d.obligations, trace=[[int(a), b, c] for a, b, c in d.trace])
                E['conditions'][cond] = dict(injected=desc, flipped=bool(ctx.get('flipped', np.zeros(len(yy)))[
                    target_rows[e][0]]), frames=frames, policies=pol, attribution=attr.get(cond, {}).get(str(e)))
                print(f'  edge {e} [{cond}]: ' + ', '.join(f'{p} {pol[p]["outcome"]}@{pol[p]["frames_used"]}'
                                                         for p in POLICIES), flush=True)

    # context for the mini-map: every scored edge near the chosen ones, and the drive path near them
    keep = set()
    for e in targets:
        c = table[e]['poly'].mean(0)
        keep |= {int(k) for k, v in table.items() if np.linalg.norm(v['poly'].mean(0) - c) < 45}
    result['context_edges'] = [dict(edge=k, label=int(table[k]['label']), tag=table[k]['tag'],
                                    poly=table[k]['poly'].round(2).tolist()) for k in sorted(keep)]
    result['targets'] = targets
    (out_dir / 'trace.js').write_text('window.TRACE = ' + json.dumps(result, separators=(',', ':')) + ';\n')
    print(f'wrote {out_dir / "trace.js"} ({len(targets)} edges)')


if __name__ == '__main__':
    main()
