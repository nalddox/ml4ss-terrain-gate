"""Executable checkers for the action gate (layer 3). Deterministic; no learning; no code shared with the
LiDAR view's descriptor (src/features.py).

C1 geometric step height: RANSAC ground plane on the raw LiDAR footprint crop, then the largest height jump
   between consecutive along-track cells inside the robot's corridor (steps across the direction of travel). FAIL if the jump is at least h_lim; UNRESOLVED if the
   crop has fewer than n_min points (missing evidence is never PASS). It shares the LiDAR sensor with the
   fusion's LiDAR view; that dependence is a stated limitation.
C2 fusion conflict: the largest pairwise conflict between per-view opinions. UNRESOLVED if >= kappa (the views
   disagree, e.g. a stale map against the sensors); PASS otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PASS, FAIL, UNRESOLVED = 'pass', 'fail', 'unresolved'


@dataclass
class CheckResult:
    status: str
    value: float | None
    message: str


def ransac_plane(p, iters=200, tol=0.03, max_tilt_deg=20.0, seed=0):
    """Plane (n, d) with n . x + d = 0, n pointing up, fit to the largest inlier set. Deterministic given seed."""
    rng = np.random.default_rng(seed)
    best, best_count = None, -1
    cos_max = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        if n[2] < 0:
            n = -n
        if n[2] < cos_max:
            continue
        d = -n @ a
        count = int((np.abs(p @ n + d) <= tol).sum())
        if count > best_count:
            best, best_count = (n, d), count
    if best is None:
        return np.array([0.0, 0.0, 1.0]), -float(np.median(p[:, 2]))
    n, d = best
    inl = np.abs(p @ n + d) <= tol           # least-squares refit on inliers
    q = p[inl]
    c = q.mean(0)
    n = np.linalg.svd(q - c)[2][-1]
    n = n if n[2] > 0 else -n
    return n, -n @ c


def c1_step_height(points, n_points, h_lim=0.05, n_min=200, corridor=0.5, cell=0.25, min_cell_pts=3, band=0.3,
                   seed=0):
    """Largest step across the direction of travel inside the robot's swept corridor.

    points [P,3] (zero-padded, n_points valid) are relative to the edge's closest point, which lies on the edge
    centreline. The travel direction is the principal axis of the crop's xy footprint (the crop is a buffer
    around the edge). Steps parallel to travel (grass beside a sidewalk) are not hazards, so only height jumps
    between consecutive along-track cells in the same 0.5 m cross-track lane count. Residuals are taken from a
    RANSAC ground plane and limited to +-band (taller returns are obstacles or people, not steps).
    """
    p = np.asarray(points[:n_points], dtype=np.float64)
    if len(p) >= 3:
        xy = p[:, :2] - p[:, :2].mean(0)
        axis = np.linalg.svd(xy, full_matrices=False)[2][0]
        along, cross = p[:, :2] @ axis, p[:, :2] @ np.array([-axis[1], axis[0]])
        p, along, cross = p[np.abs(cross) <= corridor], along[np.abs(cross) <= corridor], cross[np.abs(cross) <= corridor]
    if len(p) < n_min:
        return CheckResult(UNRESOLVED, None, f'C1: {len(p)} corridor points < n_min={n_min}; step height unknown')
    n, d = ransac_plane(p, seed=seed)
    r = p @ n + d
    keep = np.abs(r) <= band
    r, along, cross = r[keep], along[keep], cross[keep]
    lane = np.floor(cross / 0.5).astype(np.int64)
    cell_i = np.floor(along / cell).astype(np.int64)
    med = {}
    for key in set(zip(lane.tolist(), cell_i.tolist())):
        sel = (lane == key[0]) & (cell_i == key[1])
        if sel.sum() >= min_cell_pts:
            med[key] = float(np.median(r[sel]))
    pairs = [(abs(m - med[(ln, ci + 1)])) for (ln, ci), m in med.items() if (ln, ci + 1) in med]
    if not pairs:
        return CheckResult(UNRESOLVED, None, f'C1: no adjacent populated cells in the corridor; step height unknown')
    step = max(pairs)
    if step >= h_lim:
        return CheckResult(FAIL, step, f'C1: max step {step:.3f} m >= h_lim {h_lim} m (n={len(p)})')
    return CheckResult(PASS, step, f'C1: max step {step:.3f} m < h_lim {h_lim} m (n={len(p)})')


def c2_conflict(conflict, kappa=0.5):
    """conflict: largest pairwise view conflict for one row (from EvidentialFusion.opinions)."""
    if conflict is None or not np.isfinite(conflict):
        return CheckResult(UNRESOLVED, None, 'C2: no view opinions; conflict unknown')
    if conflict >= kappa:
        return CheckResult(UNRESOLVED, float(conflict), f'C2: view conflict {conflict:.3f} >= kappa {kappa}')
    return CheckResult(PASS, float(conflict), f'C2: view conflict {conflict:.3f} < kappa {kappa}')
