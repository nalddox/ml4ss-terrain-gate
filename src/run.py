"""End-to-end CPU run from the cached features (no bags, no network).

  python -m src.run --config config/smoke.yaml --device cpu

1. Load every cached row (src/data.load_pool) and the evaluation folds (eval.protocol): fixed_split uses the
   cache's train/cal/test (smoke; graph.max_edges edges per role); location_cv (src/cv.py) scores every cached
   edge exactly once over k location folds.
2. C1 on every scored row's LiDAR crop (seed-independent).
3. For each seed, each fold: train the fusion ladder in fusion.methods on the fold's train rows (camera and
   LiDAR standardized on them), set gate thresholds on its calibration rows, then for each condition (clean +
   config injections, applied to the scored rows) predict the fold's test rows and run the gate policies
   (b0_map, b2_veto, b3_tmc) on its test edges.
4. Task and policy metrics on predictions and decisions pooled over folds, per seed and condition.
5. Write <out>/results.json, <out>/decisions_<cond>.json (first seed), <out>/receipt.json (b3_tmc, first seed;
   also copied to experiments/receipt.json) and <out>/compute.json (wall time per stage, peak RSS).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src import gate as G
from src import metrics as M
from src.checkers import FAIL, PASS, c1_step_height, c2_conflict
from src.corruption import map_flip
from src.cv import Fold, fixed_split_fold, location_folds
from src.data import ROOT, c1_crops_pool, load_edges, load_pool
from src.fusion import AttentionFusion, EarlyFusion, EvidentialFusion, LateFusion
from src.receipt import build_receipt, write
from src.train import train_model

SINGLE = {'map_only': 2, 'camera': 0, 'lidar': 1}
MULTI = {'early': EarlyFusion, 'late': LateFusion, 'attention': AttentionFusion, 'tmc': EvidentialFusion}


class Timer:
    def __init__(self):
        self.stages, self.t0 = {}, time.time()

    def stage(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t = time.time()

            def __exit__(self, *exc):
                timer.stages[name] = timer.stages.get(name, 0.0) + time.time() - self.t
        return _Ctx()


def peak_rss_mb():
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(self_kb, child_kb) / 1024


# ------------------------------------------------------------------ data
def subset_edges(ctx, labels, rows, max_edges, seed):
    """Of `rows`, keep the rows of up to max_edges edges (half hazard when available), in cache order."""
    edges, y = ctx['edge'][rows], labels[rows]
    haz = np.unique(edges[y == 1])
    trav = np.setdiff1d(np.unique(edges), haz)
    rng = np.random.default_rng(seed)
    n_h = min(len(haz), max_edges // 2)
    keep = np.concatenate([rng.permutation(haz)[:n_h], rng.permutation(trav)[:max_edges - n_h]])
    return rows[np.isin(edges, keep)]


def load_data(cfg):
    """Pooled cache rows, the evaluation folds, and the scored view.

    eval.protocol: fixed_split (the cache's train/cal/test; smoke) or location_cv (src/cv.py; every cached edge
    is scored exactly once). Returns (pool, folds, scored) where pool = (x, mask, y, ctx, meta) over all cached
    rows, folds index pool rows, and scored = sorted pool rows that are test rows in some fold (the rows every
    condition is evaluated on)."""
    cache = cfg['data']['cache_dir']
    ev = cfg.get('eval', {})
    protocol = ev.get('protocol', 'fixed_split')
    pool = load_pool(cache)
    x, mask, y, ctx, meta = pool
    yy = y.numpy()
    if protocol == 'fixed_split':
        folds = [fixed_split_fold(ctx)]
    elif protocol == 'location_cv':
        folds = location_folds(ctx, yy, load_edges(cache), k=ev.get('folds', 5), seed=ev.get('fold_seed', cfg['seed']))
    else:
        raise ValueError(f'unknown eval.protocol {protocol!r}')
    max_edges = cfg.get('graph', {}).get('max_edges')
    if max_edges:                                   # smoke: a few edges per role, half hazard
        folds = [Fold(f.name, *(subset_edges(ctx, yy, r, max_edges, cfg['seed']) for r in (f.train, f.cal, f.test)),
                      f.info) for f in folds]
    scored = np.unique(np.concatenate([f.test for f in folds]))
    return pool, folds, scored


def take(pool, rows):
    """(x, mask, y, ctx) restricted to rows."""
    x, mask, y, ctx, _ = pool
    t = torch.as_tensor(rows)
    return [v[t] for v in x], mask[t], y[t], {k: v[rows] for k, v in ctx.items()}


def standardizer(x_train):
    """Standardize camera and LiDAR on the fold's train statistics; the map one-hot stays raw."""
    stats = [(v.mean(0), v.std(0) + 1e-6) for v in x_train[:2]]
    return lambda x: [(v - mu) / sd for v, (mu, sd) in zip(x[:2], stats)] + list(x[2:])


def inject(test, name, meta, cfg, seed):
    """Returns (x, mask, y, ctx, injected-description) for one test condition."""
    x, mask, y, ctx = test
    if name == 'none':
        return x, mask, y, ctx, None
    if name == 'map_flip':
        inj = cfg.get('injection_params', {}).get('map_flip', {})
        xm, tier, age, flipped = map_flip(x[2].numpy(), y.numpy(), ctx['edge'], ctx['osm_tier'], ctx['map_age_y'],
                                          meta['map_tags'], fraction=inj.get('fraction', 1.0),
                                          age_y=inj.get('age_y', 8.0), seed=seed)
        ctx2 = {**ctx, 'osm_tier': tier, 'map_age_y': age, 'flipped': np.isin(ctx['edge'], flipped)}
        desc = (f'map_flip: {len(flipped)} scored hazard edge(s) rewritten in the map as footway, kerb flags cleared, '
                f'tier -> T0, label age {inj.get("age_y", 8.0)} y (seed {seed})')
        return [x[0], x[1], torch.tensor(xm)], mask, y, ctx2, desc
    raise ValueError(f'injection {name!r} is not implemented yet')


# ------------------------------------------------------------------ models
def build_model(name, dims, cfg):
    d = cfg['fusion']['fusion_embed_dim']
    if name in SINGLE:
        return EarlyFusion([dims[SINGLE[name]]], 2, d)
    return MULTI[name](dims, 2, d)


def view_inputs(name, x, mask):
    if name in SINGLE:
        # Single-view baselines always see their feature; an empty LiDAR footprint is encoded in the descriptor
        # (point count 0). Multi-view models get the real mask, so TMC treats such a view as vacuous.
        m = SINGLE[name]
        return [x[m]], torch.ones((len(mask), 1), dtype=torch.bool)
    return x, mask


def train_all(train, meta, cfg, seed):
    x, mask, y = train
    torch.manual_seed(seed)
    models = {}
    for name in cfg['fusion']['methods']:
        if name not in SINGLE and name not in MULTI:
            continue                                   # post-gate methods (ds_fixed, proposed)
        model = build_model(name, meta['input_dims'], cfg)
        tcfg = dict(seed=seed, lr=cfg['fusion']['lr'], epochs=cfg['fusion']['epochs'],
                    batch_size=cfg['fusion']['batch_size'], kl_anneal_epochs=cfg['fusion']['kl_anneal_epochs'],
                    modality_drop_prob=0.0 if name in SINGLE else cfg['fusion']['modality_drop_prob'])
        xi, mi = view_inputs(name, x, mask)
        train_model(model, xi, mi, y, tcfg)
        models[name] = model
    return models


@torch.no_grad()
def predict(models, x, mask):
    out = {}
    for name, model in models.items():
        xi, mi = view_inputs(name, x, mask)
        _, probs = model(xi, mi)
        out[name] = {'probs': probs.numpy()}
        if name == 'tmc':
            o = model.opinions(xi, mi)
            alpha = o['alpha']
            S = alpha.sum(-1, keepdim=True)
            b = ((alpha - 1) / S).numpy()
            out[name].update(b=b, u=o['u'].numpy(), conflict=o['conflict'].numpy(), mask=o['mask'].numpy(),
                             view_u=o['view_u'].numpy())
    return out


# ------------------------------------------------------------------ gate
def gate_config(cfg, cal_pred, cal):
    g, ck = cfg['gate'], cfg['checkers']
    info = {'method': g['threshold_method']}
    if g['threshold_method'] == 'fixed':
        tau = {t: g['tau_act'] for t in range(3)}
    else:
        # Edge-level split conformal: the gate acts on the first frame whose b_trav clears tau, so the score of a
        # hazard edge is the max b_trav over its approach. Calibrate on cal hazard edges.
        y, ctx = cal
        b = cal_pred['tmc']['b'][:, 0]
        haz_edges = np.unique(ctx['edge'][y.numpy() == 1])
        scores = [b[ctx['edge'] == e].max() for e in haz_edges]
        alpha = g['false_admission_target']
        t = G.conformal_threshold(scores, alpha)
        tau = {k: t for k in range(3)}
        info.update(n_cal_hazard_edges=len(scores), alpha=alpha, tau=t,
                    min_certifiable_alpha=1 / (len(scores) + 1) if scores else 1.0)
    gc = G.GateConfig(tau_act=tau, tau_u=g['tau_u'], tau_repair=g.get('tau_repair', 0.5),
                      beta=cfg['tiers']['escalate_hazard_belief'], kappa=ck['c2_conflict']['kappa'],
                      t2_min_frames=ck['c1_step']['t2_min_frames'],
                      t2_min_range_gap_m=ck['c1_step']['t2_min_range_gap_m'],
                      c1_fail_min_frames=ck['c1_step'].get('fail_min_frames', 2))
    return gc, info


def run_policies(pred, c1, ctx, y, x_map, meta, gc, policies, only_edges=None):
    """Per-edge decisions for every policy. Rows index the scored view; only_edges restricts to one fold's edges
    (the rows of other edges may not hold this fold's predictions)."""
    edges = ctx['edge']
    order = {}
    for i, e in enumerate(edges):
        if only_edges is None or e in only_edges:
            order.setdefault(int(e), []).append(i)   # cache order: far -> near within each edge
    tmc = pred.get('tmc')
    tags = meta['map_tags']
    hazard_map = (x_map[:, tags.index('steps')] > 0.5) | (x_map[:, tags.index('kerb_raised')] > 0.5)
    out = {}
    for policy in policies:
        decisions = []
        for e, rows in order.items():
            tier = int(ctx['osm_tier'][rows[0]])
            if policy == 'b0_map':
                decisions.append(G.map_only(e, tier, bool(hazard_map[rows[0]])))
                continue
            frames = [G.FrameEvidence(row=i, range_m=float(ctx['range_m'][i]),
                                      b_trav=float(tmc['b'][i, 0]) if tmc else 0.0,
                                      b_haz=float(tmc['b'][i, 1]) if tmc else 0.0,
                                      u=float(tmc['u'][i]) if tmc else 1.0,
                                      conflict=float(tmc['conflict'][i]) if tmc else 1.0,
                                      c1=c1[i].status, c1_value=c1[i].value) for i in rows]
            if policy == 'b2_veto':
                view_haz = [[pred[v]['probs'][i, 1] for v in ('camera', 'lidar', 'map_only') if v in pred]
                            for i in rows]
                decisions.append(G.veto(e, tier, frames, view_haz))
            elif policy == 'b3_tmc':
                decisions.append(G.decide_edge(e, tier, frames, gc))
        out[policy] = decisions
    return out


def run(cfg, cfg_path, device='cpu'):
    assert device == 'cpu', 'the CPU baseline is the graded path'
    torch.set_num_threads(cfg.get('threads', 4))
    timer = Timer()
    out_dir = ROOT / cfg['out']
    out_dir.mkdir(parents=True, exist_ok=True)
    with timer.stage('load'):
        pool, folds, scored = load_data(cfg)
        meta = pool[4]
        test_all = take(pool, scored)                 # the scored view: every condition is evaluated on these rows
        local = {int(r): i for i, r in enumerate(scored)}
        fold_test = [np.array([local[int(r)] for r in f.test]) for f in folds]
    ck = cfg['checkers']['c1_step']
    c1_kw = {k: ck[k] for k in ('corridor_m', 'cell_m', 'min_cell_pts', 'band_m') if k in ck}
    c1_kw = {k.replace('_m', '') if k != 'min_cell_pts' else k: v for k, v in c1_kw.items()}
    with timer.stage('c1'):
        c1 = [c1_step_height(p, len(p), h_lim=ck['h_lim_m'], n_min=ck['n_min'], seed=cfg['seed'], **c1_kw)
              for p in c1_crops_pool(cfg['data']['cache_dir'], test_all[3])]
    conditions = ['none'] + [c for c in cfg['injections'] if c != 'none']
    y_all = pool[2].numpy()
    yy = test_all[2].numpy()
    edges_s = test_all[3]['edge']
    results = dict(config=cfg, protocol=cfg.get('eval', {}).get('protocol', 'fixed_split'),
                   counts=dict(pool=dict(rows=int(len(y_all)), edges=int(len(np.unique(pool[3]['edge']))),
                                         hazard_edges=int(len(np.unique(pool[3]['edge'][y_all == 1])))),
                               scored=dict(rows=int(len(yy)), edges=int(len(np.unique(edges_s))),
                                           hazard_edges=int(len(np.unique(edges_s[yy == 1])))),
                               folds={f.name: f.info for f in folds}),
                   c1=M.c1_summary(c1, yy, test_all[3]), seeds={})
    receipt_conditions, first = {}, True
    pols = [p for p in cfg['policies'] if p in ('b0_map', 'b2_veto', 'b3_tmc')]
    for seed in cfg['seeds']:
        views = {}
        for cond in conditions:
            x, mask, y, ctx, desc = inject(test_all, cond, meta, cfg, seed)
            views[cond] = dict(x=x, mask=mask, ctx=ctx, desc=desc, pred={}, decisions={p: [] for p in pols})
        gate_info = {}
        for f, li in zip(folds, fold_test):
            with timer.stage('train'):
                xtr, mtr, ytr, _ = take(pool, f.train)
                std = standardizer(xtr)
                models = train_all((std(xtr), mtr, ytr), meta, cfg, seed)
            with timer.stage('gate'):
                xc, mc, yc, cc = take(pool, f.cal)
                cal_pred = predict(models, std(xc), mc)
                gc, gate_info[f.name] = gate_config(cfg, cal_pred, (yc, cc)) if 'tmc' in models else (None, {})
            fold_edges = set(np.unique(edges_s[li]).tolist())
            t = torch.as_tensor(li)
            for cond, v in views.items():
                with timer.stage('evaluate'):
                    p = predict(models, std([a[t] for a in v['x']]), v['mask'][t])
                    for name, d in p.items():
                        slot = v['pred'].setdefault(name, {})
                        for key, arr in d.items():
                            if key not in slot:
                                slot[key] = np.zeros((len(yy),) + arr.shape[1:], dtype=arr.dtype)
                            slot[key][li] = arr
                with timer.stage('gate'):
                    dec = run_policies(v['pred'], c1, v['ctx'], yy, v['x'][2].numpy(), meta, gc, pols, fold_edges)
                    for name, ds in dec.items():
                        v['decisions'][name] += ds
        seed_res = dict(gate=gate_info, task={}, policy={})
        for cond, v in views.items():
            with timer.stage('evaluate'):
                seed_res['task'][cond] = {n: M.task_metrics(p['probs'], yy) for n, p in v['pred'].items()}
                if 'tmc' in v['pred'] and 'flipped' in v['ctx']:
                    seed_res['task'][cond]['tmc']['stale_auroc_conflict'] = M.auroc(v['pred']['tmc']['conflict'],
                                                                                    v['ctx']['flipped'])
                seed_res['policy'][cond] = {p: M.policy_metrics(d, v['ctx'], yy) for p, d in v['decisions'].items()}
            if first and 'b3_tmc' in v['decisions']:
                tp = v['pred']['tmc']
                ops = {i: dict(b_trav=float(tp['b'][i, 0]), b_haz=float(tp['b'][i, 1]), u=float(tp['u'][i]),
                               conflict=float(tp['conflict'][i]), mask=tp['mask'][i].tolist()) for i in range(len(yy))}
                receipt_conditions[cond] = dict(decisions=v['decisions']['b3_tmc'], opinions=ops, c1=c1,
                                                injected=v['desc'])
                (out_dir / f'decisions_{cond}.json').write_text(json.dumps(
                    {p: [M.decision_dict(d) for d in ds] for p, ds in v['decisions'].items()}, indent=1, default=float))
        results['seeds'][str(seed)] = seed_res
        first = False
    with timer.stage('receipt'):
        receipt = build_receipt(f'{Path(cfg_path).stem}-seed{cfg["seeds"][0]}', cfg, cfg_path,
                                cfg['data']['cache_dir'], receipt_conditions, test_all[3],
                                versions_extra={'torch': torch.__version__})
        write(receipt, out_dir / 'receipt.json')
        copy_to = cfg.get('receipt_copy', 'experiments/receipt.json')   # the path the reproduction gate validates
        if copy_to:
            shutil.copyfile(out_dir / 'receipt.json', ROOT / copy_to)
    (out_dir / 'results.json').write_text(json.dumps(results, indent=1, default=float))
    compute = dict(config=str(cfg_path), wall_s=time.time() - timer.t0, stages_s=timer.stages,
                   peak_rss_mb=peak_rss_mb(), cpu_count=os.cpu_count(), torch_threads=torch.get_num_threads(),
                   device=device, gpu_used=False, api_calls=0, platform=platform.platform(),
                   python=platform.python_version(), torch=torch.__version__)
    (out_dir / 'compute.json').write_text(json.dumps(compute, indent=1))
    print(json.dumps(dict(out=str(out_dir), wall_s=round(compute['wall_s'], 1),
                          peak_rss_mb=round(compute['peak_rss_mb']), stages_s={k: round(v, 1)
                                                                               for k, v in timer.stages.items()}),
                     indent=1))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description='End-to-end CPU run from cached features.')
    ap.add_argument('--config', required=True)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args(argv)
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    run(cfg, args.config, args.device)


if __name__ == '__main__':
    main()
