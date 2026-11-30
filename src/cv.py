"""Location cross-validation over the cached edges (evaluation protocol; no learning).

The fixed split (train/cal/test by 80 m blocks) leaves 12 test and 13 calibration hazard edges, so the smallest
certifiable false-admission rate is ~0.07 and every rate has a wide interval. Cross-validation scores every
cached edge exactly once instead:

* The location blocks (edges.json `location`) are dealt into k folds, sorted by hazard-edge count (ties broken
  by a seeded permutation) and dealt in snake order (0..k-1, k-1..0, ...) so every fold gets hazards.
* Fold f: blocks of fold f are test, blocks of fold (f+1) mod k are calibration (conformal thresholds), the
  rest are train.
* Buffers are asymmetric so no edge is lost from scoring: a test edge is always kept; a calibration edge is
  dropped if any point within buffer_m of it lies in a test block; a train edge is dropped if any point within
  buffer_m of it lies in a test or calibration block. So no training edge is within buffer_m of an edge it is
  evaluated or calibrated on.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.graph import densify

TRAIN, CAL, TEST = 'train', 'cal', 'test'


@dataclass
class Fold:
    name: str
    train: np.ndarray     # row indices into the pooled arrays
    cal: np.ndarray
    test: np.ndarray
    info: dict


def touched_locations(edges, block_m, buffer_m):
    """edge id -> set of location ids within buffer_m of the edge (same rule as graph.split_edges)."""
    loc_of_block = {tuple(e['block']): e['location'] for e in edges.values()}
    offs = np.array([[0, 0], [buffer_m, 0], [-buffer_m, 0], [0, buffer_m], [0, -buffer_m]])
    out = {}
    for eid, e in edges.items():
        pts = (densify(e['poly'], 1.0)[:, None, :] + offs[None]).reshape(-1, 2)
        blocks = {tuple(b) for b in np.floor(pts / block_m).astype(int)}
        out[eid] = {loc_of_block[b] for b in blocks if b in loc_of_block}
    return out


def assign_folds(ctx, labels, k, seed):
    """location id -> fold index, balanced by hazard edges."""
    edges, locs, y = np.asarray(ctx['edge']), np.asarray(ctx['location']), np.asarray(labels)
    loc_ids = np.unique(locs)
    if len(loc_ids) < k:
        raise ValueError(f'{len(loc_ids)} location blocks cannot make {k} folds')
    haz = np.array([len(np.unique(edges[(locs == l) & (y == 1)])) for l in loc_ids])
    n_edges = np.array([len(np.unique(edges[locs == l])) for l in loc_ids])
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.permutation(len(loc_ids)), -n_edges, -haz))
    snake = [j % k if (j // k) % 2 == 0 else k - 1 - j % k for j in range(len(order))]
    return {int(loc_ids[i]): snake[j] for j, i in enumerate(order)}


def location_folds(ctx, labels, edge_table, k=5, seed=0):
    """k Fold objects over pooled rows (ctx from data.load_pool, edge_table from data.load_edges)."""
    fold_of = assign_folds(ctx, labels, k, seed)
    touched = touched_locations(edge_table['edges'], edge_table['block_m'], edge_table['buffer_m'])
    edges, locs, y = np.asarray(ctx['edge']), np.asarray(ctx['location']), np.asarray(labels)
    row_fold = np.array([fold_of[int(l)] for l in locs])
    folds = []
    for f in range(k):
        cal_f = (f + 1) % k
        role = lambda loc: TEST if fold_of.get(loc) == f else CAL if fold_of.get(loc) == cal_f else TRAIN
        drop = set()
        for e in np.unique(edges):
            own = role(int(locs[edges == e][0]))
            near = {role(l) for l in touched[int(e)]}
            if (own == CAL and TEST in near) or (own == TRAIN and (TEST in near or CAL in near)):
                drop.add(int(e))
        keep = ~np.isin(edges, list(drop))
        idx = {r: np.flatnonzero(keep & (row_fold == fi)) for r, fi in ((TEST, f), (CAL, cal_f))}
        idx[TRAIN] = np.flatnonzero(keep & (row_fold != f) & (row_fold != cal_f))
        info = {r: dict(rows=int(len(ix)), edges=int(len(np.unique(edges[ix]))),
                        hazard_edges=int(len(np.unique(edges[ix][y[ix] == 1])))) for r, ix in idx.items()}
        info['buffer_dropped_edges'] = len(drop)
        info['test_locations'] = sorted(l for l, fi in fold_of.items() if fi == f)
        folds.append(Fold(f'fold{f}', idx[TRAIN], idx[CAL], idx[TEST], info))
    return folds


def fixed_split_fold(ctx):
    """The cache's own train/cal/test split as a single Fold (buffer rows unused)."""
    s = np.asarray(ctx['src_split'])
    return Fold('fixed', np.flatnonzero(s == TRAIN), np.flatnonzero(s == CAL), np.flatnonzero(s == TEST),
                {'protocol': 'fixed_split'})
