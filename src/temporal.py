"""Post-hoc evidential methods over trained heads (layer 2): the proposed fusion, calibrated TMC and fixed DS.

All three turn per-row view evidence into a fused opinion (b, u) and a conflict K; any value they fit is set
on the fold's calibration rows only (minimum NLL of the fused expected probability).

ProposedFusion (the paper), given SensorEvidence heads for camera and LiDAR:
  (a) Map view: a fixed opinion from the OSM tag (steps or raised kerb -> hazard; 'other' -> vacuous; else
      traversable), discounted by label age: b' = r b, u' = 1 - r (1 - u), r = r_max exp(-age / tau_a),
      r_max < 1. The map is never dogmatic, and an old label adds uncertainty, not hazard belief.
  (b) Evidence temperature per sensor view (e / T), against the evidence saturation seen in TMC (u -> 0).
  (c) Temporal accumulation over the approach: per-frame sensor evidence (camera combined with LiDAR) is
      summed over the edge's frames so far, far -> near, weighted by w(range) = exp(-range / rho) and scaled
      by lam (< 1 to account for correlated frames). The static map is combined once with the accumulated
      sensor opinion, never once per frame, so repetition cannot make it dogmatic.
  (d) Conflict is kept: views are combined with Yager's rule (conflict mass -> uncertainty), and the reported
      K is the larger of the camera-LiDAR conflict on this frame and the accumulated-sensor-vs-map conflict
      (the stale-map signal checker C2 reads).
  Ablations switch one part off: use_age=False (r = r_max), temporal=False (single frame), rule='dempster'.

TMCCalibrated: the trained TMC heads with per-view evidence temperatures (b); Dempster combination.
DSFixed: hand-set Dempster-Shafer masses, no training (Valente et al.): LiDAR from the height-jump and
  fraction-above-0.1 m entries of the raw descriptor; map from the steps / raised-kerb tags. Camera unused.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

K_CLASSES = 2
# raw LiDAR descriptor layout (src/features.lidar_descriptor): 20 histogram bins, then
# log1p(n), p95-p5 spread, median dz, cell height jump, fraction |dz| > 0.1 m, range / 12
LIDAR_JUMP, LIDAR_FRAC_HIGH = 23, 24


# ------------------------------------------------------------------ opinion algebra (numpy)
def op_from_ev(e):
    s = e.sum(-1) + K_CLASSES
    return e / s[..., None], K_CLASSES / s


def ev_from_op(b, u):
    return b * (K_CLASSES / np.maximum(u, 1e-12))[..., None]


def conflict(b1, b2):
    return b1.sum(-1) * b2.sum(-1) - (b1 * b2).sum(-1)


def combine(b1, u1, b2, u2, rule='yager'):
    c = conflict(b1, b2)
    b = b1 * b2 + b1 * u2[..., None] + b2 * u1[..., None]
    if rule == 'dempster':
        s = 1.0 / np.maximum(1.0 - c, 1e-12)
        return b * s[..., None], u1 * u2 * s, c
    return b, u1 * u2 + c, c


def fuse_views(b, u, mask, rule):
    """Combine views [N,V,K] left to right; missing views are vacuous. Returns (b, u)."""
    fb, fu = np.zeros_like(b[:, 0]), np.ones_like(u[:, 0])
    for v in range(b.shape[1]):
        vb = np.where(mask[:, v, None], b[:, v], 0.0)
        vu = np.where(mask[:, v], u[:, v], 1.0)
        fb, fu, _ = combine(fb, fu, vb, vu, rule)
    return fb, fu


def expected_probs(b, u):
    return b + u[:, None] / K_CLASSES


def nll(b, u, y):
    p = np.clip(expected_probs(b, u)[np.arange(len(y)), y], 1e-7, 1.0)
    return float(-np.log(p).mean())


# ------------------------------------------------------------------ map view and accumulation
def map_opinion(x_map, age_y, tags, r_max, tau_a, use_age=True):
    """Age-discounted map opinion (b [N,K], u [N]) from the tag one-hot (not learned)."""
    hazard = (x_map[:, tags.index('steps')] > 0.5) | (x_map[:, tags.index('kerb_raised')] > 0.5)
    vacuous = (x_map[:, tags.index('other')] > 0.5) & ~hazard
    b = np.zeros((len(x_map), K_CLASSES))
    b[hazard, 1] = 1.0
    b[~hazard & ~vacuous, 0] = 1.0
    u = vacuous.astype(np.float64)
    r = r_max * (np.exp(-np.asarray(age_y, dtype=np.float64) / tau_a) if use_age else np.ones(len(x_map)))
    return r[:, None] * b, 1.0 - r * (1.0 - u)


def accumulate(e, edge, range_m, lam=1.0, rho=np.inf):
    """Cumulative weighted evidence over each edge's approach (far -> near): row i gets
    lam * sum of w(range_j) e_j over the frames j of its edge at range >= range_i (ties: cache order)."""
    order = np.lexsort((-np.asarray(range_m), np.asarray(edge)))
    w = np.exp(-np.asarray(range_m, dtype=np.float64) / rho) if np.isfinite(rho) else np.ones(len(e))
    we = ((lam * w)[:, None] * e)[order]
    cs = np.cumsum(we, axis=0)
    ed = np.asarray(edge)[order]
    start = np.r_[True, ed[1:] != ed[:-1]]
    first = np.flatnonzero(start)[np.cumsum(start) - 1]       # index of each row's group start
    out = np.empty_like(e)
    out[order] = cs - (cs[first] - we[first])
    return out


# ------------------------------------------------------------------ methods
def _evidence(model, x, mask):
    with torch.no_grad():
        ev, m = model.view_evidence(x, mask)
    return ev.numpy().astype(np.float64), m.numpy()


class ProposedFusion:
    """Proposed fusion over trained SensorEvidence heads; see the module docstring."""

    GRID = dict(T=[1, 3, 10, 30, 100], r_max=[0.2, 0.4, 0.6, 0.8, 0.95], tau_a=[2, 5, 10, 20],
                lam=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0], rho=[np.inf, 8.0, 4.0])

    def __init__(self, heads, tags, use_age=True, temporal=True, rule='yager'):
        self.heads, self.tags = heads, tags
        self.use_age, self.temporal, self.rule = use_age, temporal, rule
        self.params = dict(T=[1.0, 1.0], r_max=0.8, tau_a=10.0, lam=1.0, rho=np.inf)

    def _opinions(self, ev, sm, x_map, ctx, p, map_on=None, map_clear=False):
        b, u = op_from_ev(ev / np.asarray(p['T'], dtype=np.float64)[None, :, None])
        sb, su = fuse_views(b, u, sm, self.rule)
        both = sm.all(1)
        k_cs = np.where(both, conflict(np.where(sm[:, :1], b[:, 0], 0), np.where(sm[:, 1:], b[:, 1], 0)), 0.0)
        if self.temporal:
            acc = accumulate(ev_from_op(sb, su), ctx['edge'], ctx['range_m'], p['lam'], p['rho'])
            sb, su = op_from_ev(acc)
        if map_clear:                           # A3 intervention: a fresh walkway label
            x_map = np.zeros_like(x_map)
            x_map[:, self.tags.index('footway')] = 1.0
            ctx = {**ctx, 'map_age_y': np.zeros(len(x_map))}
        mb, mu = map_opinion(x_map, ctx['map_age_y'], self.tags, p['r_max'], p['tau_a'], self.use_age)
        map_on = np.ones(len(sm), bool) if map_on is None else np.asarray(map_on, bool)
        mb, mu = np.where(map_on[:, None], mb, 0.0), np.where(map_on, mu, 1.0)   # masked map -> vacuous
        fb, fu, k_map = combine(sb, su, mb, mu, self.rule)
        view_u = np.stack([u[:, 0], u[:, 1], mu], 1)
        return dict(b=fb, u=fu, conflict=np.maximum(k_cs, k_map), conflict_map=k_map, view_u=view_u,
                    mask=np.c_[sm, map_on], probs=expected_probs(fb, fu))

    def fit(self, x, mask, raw, ctx, y):
        ev, sm = _evidence(self.heads, x, mask)
        x_map, y = raw[2].numpy(), np.asarray(y)
        g = self.GRID
        # (b) temperatures on the single-frame sensor opinion
        best = None
        for tc, tl in itertools.product(g['T'], g['T']):
            b, u = op_from_ev(ev / np.array([tc, tl], dtype=np.float64)[None, :, None])
            fb, fu = fuse_views(b, u, sm, self.rule)
            s = nll(fb, fu, y)
            if best is None or s < best[0]:
                best = (s, [float(tc), float(tl)])
        p = dict(self.params, T=best[1])
        # (a) map discount and (c) accumulation, jointly
        grid = itertools.product(g['r_max'], g['tau_a'] if self.use_age else [np.inf],
                                 g['lam'] if self.temporal else [1.0], g['rho'] if self.temporal else [np.inf])
        best = None
        for r_max, tau_a, lam, rho in grid:
            q = dict(p, r_max=r_max, tau_a=tau_a, lam=lam, rho=rho)
            o = self._opinions(ev, sm, x_map, ctx, q)
            s = nll(o['b'], o['u'], y)
            if best is None or s < best[0]:
                best = (s, q)
        self.params = {k: (float(v) if np.isscalar(v) else v) for k, v in best[1].items()}
        self.params['cal_nll'] = best[0]
        # A3 "clear" intervention value per sensor view: the 95th percentile of its traversable-class evidence on
        # calibration traversable rows where the view is present (raw evidence, before the temperature)
        self.params['clear_ev'] = [float(np.percentile(ev[(y == 0) & sm[:, v], v, 0], 95))
                                   if ((y == 0) & sm[:, v]).any() else 0.0 for v in range(ev.shape[1])]
        return self

    def rows(self, x, mask, raw, ctx, clear=()):
        """Opinions per row; a False map column in mask makes the map view vacuous (A3 source removal). clear:
        view indices set to a confident 'traversable' reading (A3 intervention): sensor evidence (clear_ev, 0),
        map a fresh walkway label."""
        map_on = mask[:, 2].numpy() if mask.shape[1] > 2 else None
        if map_on is not None:                  # the sensor heads ignore the map column; keep their input valid
            mask = mask.clone()
            mask[:, 2] = True
        ev, sm = _evidence(self.heads, x, mask)
        for v in clear:
            if v < ev.shape[1]:
                ev[:, v] = (self.params.get('clear_ev', [0.0] * ev.shape[1])[v], 0.0)
                sm = sm.copy()
                sm[:, v] = True
        return self._opinions(ev, sm, raw[2].numpy(), ctx, self.params, map_on, map_clear=2 in clear)


class TMCCalibrated:
    """Trained TMC heads (EvidentialFusion) with per-view evidence temperatures fitted on calibration."""

    GRID = [1, 3, 10, 30, 100]

    def __init__(self, tmc):
        self.tmc, self.params = tmc, dict(T=[1.0, 1.0, 1.0])

    def _opinions(self, ev, m, T):
        b, u = op_from_ev(ev / np.asarray(T, dtype=np.float64)[None, :, None])
        fb, fu = fuse_views(b, u, m, 'dempster')
        pair = [np.where(m[:, i] & m[:, j], conflict(b[:, i], b[:, j]), 0.0)
                for i, j in itertools.combinations(range(b.shape[1]), 2)]
        return dict(b=fb, u=fu, conflict=np.max(pair, 0), view_u=u, mask=m, probs=expected_probs(fb, fu))

    def fit(self, x, mask, raw, ctx, y):
        ev, m = _evidence(self.tmc, x, mask)
        scores = [(nll(*(lambda o: (o['b'], o['u']))(self._opinions(ev, m, T)), np.asarray(y)), T)
                  for T in itertools.product(self.GRID, repeat=ev.shape[1])]
        s, T = min(scores, key=lambda t: t[0])
        self.params = dict(T=[float(t) for t in T], cal_nll=s)
        return self

    def rows(self, x, mask, raw, ctx):
        ev, m = _evidence(self.tmc, x, mask)
        return self._opinions(ev, m, self.params['T'])


class DSFixed:
    """Hand-set Dempster-Shafer masses (no training, nothing fitted)."""

    def __init__(self, tags, jump_m=0.10, frac_high=0.15, lidar_mass=0.6, map_mass=0.5):
        self.tags, self.jump_m, self.frac_high = tags, jump_m, frac_high
        self.lidar_mass, self.map_mass = lidar_mass, map_mass
        self.params = dict(jump_m=jump_m, frac_high=frac_high, lidar_mass=lidar_mass, map_mass=map_mass)

    def fit(self, *args):
        return self

    def rows(self, x, mask, raw, ctx):
        xl, xm, m = raw[1].numpy(), raw[2].numpy(), mask.numpy()
        n = len(xl)
        step = (xl[:, LIDAR_JUMP] >= self.jump_m) | (xl[:, LIDAR_FRAC_HIGH] >= self.frac_high)
        lb = np.zeros((n, K_CLASSES))
        lb[step, 1], lb[~step, 0] = self.lidar_mass, self.lidar_mass
        lu = np.full(n, 1.0 - self.lidar_mass)
        mb, mu = map_opinion(xm, ctx['map_age_y'], self.tags, self.map_mass, np.inf, use_age=False)
        views_b = np.stack([lb, mb], 1)
        views_u = np.stack([lu, mu], 1)
        vm = np.c_[m[:, 1], np.ones(n, bool)]
        fb, fu = fuse_views(views_b, views_u, vm, 'dempster')
        k = np.where(vm[:, 0], conflict(lb, mb), 0.0)
        return dict(b=fb, u=fu, conflict=k, view_u=np.c_[np.ones(n), lu, mu],
                    mask=np.c_[np.zeros(n, bool), vm], probs=expected_probs(fb, fu))
