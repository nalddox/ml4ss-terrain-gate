"""End-to-end CPU run from the cached features (no bags, no network).

  python -m src.run --config config/smoke.yaml --device cpu

1. Load train/cal/test from <cache_dir> (src/data.py); smoke keeps graph.max_edges edges per split.
2. Train the fusion ladder in fusion.methods on train, for each seed.
3. C1 on every test row's LiDAR crop (seed-independent).
4. For each injection condition (clean + config injections) and seed: task metrics per method, then the gate
   policies (b0_map, b2_veto, b3_tmc) per test edge, with policy metrics.
5. Write <out>/results.json, <out>/decisions.json (first seed), <out>/receipt.json (b3_tmc, first seed; also
   copied to experiments/receipt.json) and <out>/compute.json (wall time per stage, peak RSS).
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
from src.data import ROOT, c1_crops, load_split
from src.fusion import AttentionFusion, EarlyFusion, EvidentialFusion, LateFusion
from src.receipt import build_receipt, write
from src.train import train_model

SPLITS = ('train', 'cal', 'test')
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
def subset_edges(split, max_edges, seed):
    """Keep up to max_edges edges (half hazard when available), all their rows, in cache order."""
    x, mask, y, ctx, meta = split
    edges, labels = ctx['edge'], y.numpy()
    haz = np.unique(edges[labels == 1])
    trav = np.setdiff1d(np.unique(edges), haz)
    rng = np.random.default_rng(seed)
    n_h = min(len(haz), max_edges // 2)
    keep = np.concatenate([rng.permutation(haz)[:n_h], rng.permutation(trav)[:max_edges - n_h]])
    rows = np.flatnonzero(np.isin(edges, keep))
    t = torch.as_tensor(rows)
    return [v[t] for v in x], mask[t], y[t], {k: v[rows] for k, v in ctx.items()}, meta


def load_data(cfg):
    cache = cfg['data']['cache_dir']
    data = {s: load_split(s, cache) for s in SPLITS}
    max_edges = cfg.get('graph', {}).get('max_edges')
    if max_edges:
        data = {s: subset_edges(d, max_edges, cfg['seed']) for s, d in data.items()}
    crops = c1_crops(cache, 'test')
    rows_test = data['test'][3]
    # C1 crops for the (possibly subset) test rows: locate rows by (edge, frame)
    full_ctx = load_split('test', cache)[3]
    index = {(e, f): i for i, (e, f) in enumerate(zip(full_ctx['edge'], full_ctx['frame']))}
    idx = np.array([index[(e, f)] for e, f in zip(rows_test['edge'], rows_test['frame'])], dtype=np.int64)
    c1_test = [crops[i] for i in idx]
    # standardize camera and LiDAR on train statistics; the map one-hot stays raw
    x_train = data['train'][0]
    stats = [(x.mean(0), x.std(0) + 1e-6) for x in x_train[:2]]
    for s in SPLITS:
        x = data[s][0]
        for m, (mu, sd) in enumerate(stats):
            x[m] = (x[m] - mu) / sd
    return data, c1_test, idx


def inject(test, name, meta, cfg, seed):
    """Returns (x, mask, y, ctx, injected-description) for one test condition."""
    x, mask, y, ctx, _ = test
    if name == 'none':
        return x, mask, y, ctx, None
    if name == 'map_flip':
        inj = cfg.get('injection_params', {}).get('map_flip', {})
        xm, tier, age, flipped = map_flip(x[2].numpy(), y.numpy(), ctx['edge'], ctx['osm_tier'], ctx['map_age_y'],
                                          meta['map_tags'], fraction=inj.get('fraction', 1.0),
                                          age_y=inj.get('age_y', 8.0), seed=seed)
        ctx2 = {**ctx, 'osm_tier': tier, 'map_age_y': age, 'flipped': np.isin(ctx['edge'], flipped)}
        desc = (f'map_flip: {len(flipped)} test hazard edge(s) rewritten in the map as footway, kerb flags cleared, '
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


def train_all(data, cfg, seed):
    x, mask, y, _, meta = data['train']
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
        _, _, y, ctx, _ = cal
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


def run_policies(pred, c1, ctx, y, x_map, meta, gc, policies):
    edges = ctx['edge']
    order = {}
    for i, e in enumerate(edges):
        order.setdefault(int(e), []).append(i)       # cache order: far -> near within each edge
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
        data, c1_test, _ = load_data(cfg)
        meta = data['train'][4]
    ck = cfg['checkers']['c1_step']
    c1_kw = {k: ck[k] for k in ('corridor_m', 'cell_m', 'min_cell_pts', 'band_m') if k in ck}
    c1_kw = {k.replace('_m', '') if k != 'min_cell_pts' else k: v for k, v in c1_kw.items()}
    with timer.stage('c1'):
        c1 = [c1_step_height(p, len(p), h_lim=ck['h_lim_m'], n_min=ck['n_min'], seed=cfg['seed'], **c1_kw)
              for p in c1_test]
    conditions = ['none'] + [c for c in cfg['injections'] if c != 'none']
    results = dict(config=cfg, counts={s: dict(rows=int(len(data[s][2])), hazard_rows=int(data[s][2].sum()),
                                               edges=int(len(np.unique(data[s][3]['edge']))),
                                               hazard_edges=int(len(np.unique(data[s][3]['edge'][
                                                   data[s][2].numpy() == 1]))))
                                       for s in SPLITS},
                   c1=M.c1_summary(c1, data['test'][2].numpy(), data['test'][3]), seeds={})
    receipt_conditions, first = {}, True
    for seed in cfg['seeds']:
        with timer.stage('train'):
            models = train_all(data, cfg, seed)
        with timer.stage('gate'):
            cal_pred = predict(models, data['cal'][0], data['cal'][1])
            gc, ginfo = gate_config(cfg, cal_pred, data['cal']) if 'tmc' in models else (None, {})
        seed_res = dict(gate=ginfo, task={}, policy={})
        for cond in conditions:
            if cond == 'heldout_gtown':
                continue                                  # post-gate: GTown cache not built yet
            with timer.stage('evaluate'):
                x, mask, y, ctx, desc = inject(data['test'], cond, meta, cfg, seed)
                pred = predict(models, x, mask)
                yy = y.numpy()
                seed_res['task'][cond] = {n: M.task_metrics(p['probs'], yy) for n, p in pred.items()}
                if 'tmc' in pred and 'flipped' in ctx:
                    seed_res['task'][cond]['tmc']['stale_auroc_conflict'] = M.auroc(pred['tmc']['conflict'],
                                                                                    ctx['flipped'])
            with timer.stage('gate'):
                pols = [p for p in cfg['policies'] if p in ('b0_map', 'b2_veto', 'b3_tmc')]
                decisions = run_policies(pred, c1, ctx, yy, x[2].numpy(), meta, gc, pols)
                seed_res['policy'][cond] = {p: M.policy_metrics(d, ctx, yy) for p, d in decisions.items()}
            if first and 'b3_tmc' in decisions:
                ops = {i: dict(b_trav=float(pred['tmc']['b'][i, 0]), b_haz=float(pred['tmc']['b'][i, 1]),
                               u=float(pred['tmc']['u'][i]), conflict=float(pred['tmc']['conflict'][i]),
                               mask=pred['tmc']['mask'][i].tolist()) for i in range(len(yy))}
                receipt_conditions[cond] = dict(decisions=decisions['b3_tmc'], opinions=ops, c1=c1, injected=desc)
                (out_dir / f'decisions_{cond}.json').write_text(json.dumps(
                    {p: [M.decision_dict(d) for d in ds] for p, ds in decisions.items()}, indent=1, default=float))
        results['seeds'][str(seed)] = seed_res
        first = False
    with timer.stage('receipt'):
        ctx_test = data['test'][3]
        receipt = build_receipt(f'{Path(cfg_path).stem}-seed{cfg["seeds"][0]}', cfg, cfg_path,
                                cfg['data']['cache_dir'], receipt_conditions, ctx_test,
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
