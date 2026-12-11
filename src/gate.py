"""Fail-closed, tiered action gate over an edge's approach (layer 3).

The gate consumes an edge's frames in approach order (far -> near). At each frame it sees the fused opinion
(b_trav, b_haz, u), the max pairwise view conflict K, the C1 result on that frame's LiDAR crop, and the edge's
risk tier from OSM context. Obligations:
  O1 (all tiers)  C2 PASS: K < kappa.
  O2 (T1+)        C1 PASS on this frame; for T2, PASS on >= t2_min_frames frames whose ranges differ by
                  >= t2_min_range_gap_m. O2 FAILs only when C1 FAIL persists (c1_fail_min_frames frames that far
                  apart); a single FAIL leaves O2 unresolved, so the gate takes a closer frame.
  O3 (all tiers)  b_trav >= tau_act[tier] and u <= tau_u.
  O4 (all tiers)  every claim resolves to a hashed artifact (checked when the receipt is built).
Escalation: once b_haz >= beta on any frame, the edge is treated as T2 from then on.
Decision per frame:
  Repair  if b_haz >= tau_repair, or O2 FAILs (persistent C1 FAIL).
  Act     if O1-O3 all hold.
  Defer   otherwise (the A2 "acquire" action: take the next, closer frame).
When no frames remain the edge is not admitted: Repair (removed from the route; the planner replans). Handoff
(no admissible route remains) is a route-level outcome and is evaluated with the planner (src/route.py), not here.
Invariant I1: an edge is admitted only on a frame where every obligation for its (escalated) tier holds.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.checkers import FAIL, PASS, UNRESOLVED

ACT, DEFER, REPAIR, HANDOFF = 'act', 'defer', 'repair', 'hand_off'


@dataclass
class GateConfig:
    tau_act: dict                     # tier -> threshold on b_trav
    tau_u: float = 0.2
    tau_repair: float = 0.5
    beta: float = 0.3
    kappa: float = 0.5
    t2_min_frames: int = 2
    t2_min_range_gap_m: float = 1.0
    c1_fail_min_frames: int = 2       # a C1 FAIL must persist (frames >= t2_min_range_gap_m apart) to force Repair


@dataclass
class FrameEvidence:
    row: int
    range_m: float
    b_trav: float
    b_haz: float
    u: float
    conflict: float
    c1: str                           # pass / fail / unresolved
    c1_value: float | None = None


@dataclass
class EdgeDecision:
    edge: int
    outcome: str
    reason: str
    tier_initial: int
    tier_final: int
    frames_used: int
    decision_row: int | None
    decision_range_m: float | None
    obligations: dict = field(default_factory=dict)   # name -> pass/fail/unresolved/not_required at decision
    c2_flagged: bool = False                          # O1 unresolved on any consumed frame
    trace: list = field(default_factory=list)         # per-frame (row, outcome, reason)


def _spread(ranges, n_min, gap):
    rs = sorted(ranges)
    return len(rs) >= n_min and rs[-1] - rs[0] >= (gap if n_min > 1 else 0.0)


def obligations_at(ev: FrameEvidence, tier: int, c1_pass_ranges: list, cfg: GateConfig, c1_fail_ranges=()):
    o = {'O1_conflict': PASS if ev.conflict < cfg.kappa else UNRESOLVED}
    if tier == 0:
        o['O2_step'] = 'not_required'
    elif _spread(c1_fail_ranges, cfg.c1_fail_min_frames, cfg.t2_min_range_gap_m):
        o['O2_step'] = FAIL
    elif ev.c1 == FAIL:
        o['O2_step'] = UNRESOLVED          # a single FAIL defers; it must persist to force Repair
    elif tier == 1:
        o['O2_step'] = PASS if ev.c1 == PASS else UNRESOLVED
    else:
        ok = ev.c1 == PASS and _spread(c1_pass_ranges, cfg.t2_min_frames, cfg.t2_min_range_gap_m)
        o['O2_step'] = PASS if ok else UNRESOLVED
    o['O3_opinion'] = PASS if (ev.b_trav >= cfg.tau_act[tier] and ev.u <= cfg.tau_u) else UNRESOLVED
    return o


def decide_edge(edge: int, tier: int, frames: list[FrameEvidence], cfg: GateConfig) -> EdgeDecision:
    tier0, c1_pass_ranges, c1_fail_ranges, c2_flag, trace = tier, [], [], False, []
    for n, ev in enumerate(frames, 1):
        if ev.b_haz >= cfg.beta:
            tier = 2
        if ev.c1 == PASS:
            c1_pass_ranges.append(ev.range_m)
        elif ev.c1 == FAIL:
            c1_fail_ranges.append(ev.range_m)
        o = obligations_at(ev, tier, c1_pass_ranges, cfg, c1_fail_ranges)
        c2_flag |= o['O1_conflict'] != PASS
        if ev.b_haz >= cfg.tau_repair or o['O2_step'] == FAIL:
            why = (f'hazard belief {ev.b_haz:.2f} >= {cfg.tau_repair}' if ev.b_haz >= cfg.tau_repair
                   else f'C1 FAIL on {len(c1_fail_ranges)} frames (last step {ev.c1_value or 0:.3f} m) on T{tier}')
            trace.append((ev.row, REPAIR, why))
            return EdgeDecision(edge, REPAIR, why, tier0, tier, n, ev.row, ev.range_m, o, c2_flag, trace)
        if all(v in (PASS, 'not_required') for v in o.values()):
            why = f'T{tier}: all obligations hold (b_trav {ev.b_trav:.2f}, u {ev.u:.2f}, K {ev.conflict:.2f})'
            trace.append((ev.row, ACT, why))
            return EdgeDecision(edge, ACT, why, tier0, tier, n, ev.row, ev.range_m, o, c2_flag, trace)
        pending = [k for k, v in o.items() if v not in (PASS, 'not_required')]
        trace.append((ev.row, DEFER, 'unresolved: ' + ', '.join(pending)))
    last = frames[-1] if frames else None
    o = obligations_at(last, tier, c1_pass_ranges, cfg, c1_fail_ranges) if last else {}
    why = 'no closer evidence remains; not admitted (fail-closed)'
    return EdgeDecision(edge, REPAIR, why, tier0, tier, len(frames), last.row if last else None,
                        last.range_m if last else None, o, c2_flag, trace)


def check_invariant(decision: EdgeDecision) -> list[str]:
    """I1: act only if every obligation at the decision frame is PASS or not_required."""
    if decision.outcome != ACT:
        return []
    bad = {k: v for k, v in decision.obligations.items() if v not in (PASS, 'not_required')}
    return [f'edge {decision.edge}: act with obligations {bad}'] if bad else []


def conformal_threshold(scores_hazard, alpha):
    """Split-conformal bound on false admission: the smallest tau such that at most alpha of calibration hazard
    rows have b_trav >= tau, with the (n+1) finite-sample correction. Returns 1.0+ (never act) if n is too small
    for the requested alpha."""
    s = np.sort(np.asarray(scores_hazard, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 1.0 + 1e-9
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float(s[-1]) + 1e-9
    return float(s[k - 1]) + 1e-9


# ----------------------------------------------------------------- baseline policies (no obligations)
def map_only(edge, tier, map_hazard: bool):
    """B0: trust the map and route on it."""
    return EdgeDecision(edge, REPAIR if map_hazard else ACT, 'map says ' + ('hazard' if map_hazard else 'walkway'),
                        tier, tier, 0, None, None)


def veto(edge, tier, frames: list[FrameEvidence], view_haz: list[list[float]], threshold=0.5):
    """B2: reject if any source objects (any view's hazard probability >= threshold, or C1 FAIL); act once every
    view and C1 agree the edge is clear; otherwise wait for a closer frame; repair when frames run out."""
    for n, (ev, vh) in enumerate(zip(frames, view_haz), 1):
        if any(p >= threshold for p in vh) or ev.c1 == FAIL:
            return EdgeDecision(edge, REPAIR, 'a source objects', tier, tier, n, ev.row, ev.range_m)
        if ev.c1 == PASS and len(vh) == 3:
            return EdgeDecision(edge, ACT, 'no source objects', tier, tier, n, ev.row, ev.range_m)
    last = frames[-1] if frames else None
    return EdgeDecision(edge, REPAIR, 'no closer evidence remains', tier, tier, len(frames),
                        last.row if last else None, last.range_m if last else None)
