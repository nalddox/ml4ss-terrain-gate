"""Tiered fail-closed gate: obligations, escalation, exhaustion, invariant I1, conformal threshold."""
import numpy as np

from src import gate as G
from src.checkers import FAIL, PASS, UNRESOLVED

CFG = G.GateConfig(tau_act={0: 0.8, 1: 0.85, 2: 0.9}, tau_u=0.2, tau_repair=0.5, beta=0.3, kappa=0.5,
                   t2_min_frames=2, t2_min_range_gap_m=1.0)


def fe(row, rng=5.0, bt=0.95, bh=0.01, u=0.04, k=0.05, c1=PASS, val=0.01):
    return G.FrameEvidence(row, rng, bt, bh, u, k, c1, val)


def test_t0_acts_without_c1():
    d = G.decide_edge(1, 0, [fe(0, c1=UNRESOLVED)], CFG)
    assert d.outcome == G.ACT and d.obligations['O2_step'] == 'not_required'


def test_t1_defers_until_c1_resolves_then_acts():
    d = G.decide_edge(1, 1, [fe(0, 10, c1=UNRESOLVED), fe(1, 6, c1=PASS)], CFG)
    assert d.outcome == G.ACT and d.frames_used == 2 and d.trace[0][1] == G.DEFER


def test_t2_needs_two_c1_passes_at_different_ranges():
    same = G.decide_edge(1, 2, [fe(0, 6.0), fe(1, 5.5)], CFG)          # gap 0.5 m < 1.0 m
    assert same.outcome == G.REPAIR and 'no closer evidence' in same.reason
    apart = G.decide_edge(1, 2, [fe(0, 8.0), fe(1, 6.0)], CFG)
    assert apart.outcome == G.ACT and apart.frames_used == 2


def test_single_c1_fail_defers_persistent_fail_repairs():
    one = G.decide_edge(1, 1, [fe(0, 6, c1=FAIL, val=0.14), fe(1, 4, c1=PASS)], CFG)
    assert one.outcome == G.ACT and one.trace[0][1] == G.DEFER       # one FAIL is not enough to reject
    two = G.decide_edge(1, 1, [fe(0, 6, c1=FAIL, val=0.14), fe(1, 4, c1=FAIL, val=0.15)], CFG)
    assert two.outcome == G.REPAIR and 'C1 FAIL on 2 frames' in two.reason
    close = G.decide_edge(1, 1, [fe(0, 6, c1=FAIL), fe(1, 5.5, c1=FAIL)], CFG)   # < 1 m apart: not persistent
    assert close.outcome == G.REPAIR and 'no closer evidence' in close.reason


def test_conflict_defers_and_is_flagged():
    d = G.decide_edge(1, 0, [fe(0, k=0.7), fe(1, k=0.7)], CFG)
    assert d.outcome == G.REPAIR and d.c2_flagged


def test_escalation_to_t2():
    d = G.decide_edge(1, 0, [fe(0, 9, bt=0.6, bh=0.35, u=0.05, c1=UNRESOLVED), fe(1, 5), fe(2, 3)], CFG)
    assert d.tier_final == 2 and d.outcome == G.ACT and d.frames_used == 3


def test_high_hazard_belief_repairs():
    assert G.decide_edge(1, 0, [fe(0, bt=0.3, bh=0.6)], CFG).outcome == G.REPAIR


def test_empty_approach_fails_closed():
    d = G.decide_edge(1, 0, [], CFG)
    assert d.outcome == G.REPAIR and d.frames_used == 0


def test_invariant_property():
    """I1 on random evidence: every 'act' has all obligations PASS or not_required."""
    rng = np.random.default_rng(0)
    acts = 0
    for e in range(2000):
        n = int(rng.integers(0, 6))
        frames = [fe(i, float(rng.uniform(1, 12)), float(rng.uniform(0.5, 1)), float(rng.uniform(0, 0.4)),
                     float(rng.uniform(0, 0.3)), float(rng.uniform(0, 0.8)),
                     str(rng.choice([PASS, FAIL, UNRESOLVED])), 0.02) for i in range(n)]
        for f in frames:                               # keep b + u <= 1
            f.b_trav = min(f.b_trav, 1 - f.u - f.b_haz)
        d = G.decide_edge(e, int(rng.integers(0, 3)), frames, CFG)
        assert G.check_invariant(d) == []
        acts += d.outcome == G.ACT
    assert acts > 0


def test_conformal_threshold():
    s = np.linspace(0, 0.9, 99)
    t = G.conformal_threshold(s, alpha=0.1)
    assert (s >= t).mean() <= 0.1
    assert G.conformal_threshold(s[:5], alpha=0.01) > s[:5].max()       # too few to certify -> above all
    assert G.conformal_threshold([], alpha=0.01) > 1.0


def random_frames(rng, n, c1_choices=(PASS, FAIL, UNRESOLVED)):
    frames = [fe(i, float(rng.uniform(1, 12)), float(rng.uniform(0.5, 1)), float(rng.uniform(0, 0.4)),
                 float(rng.uniform(0, 0.3)), float(rng.uniform(0, 0.8)), str(rng.choice(c1_choices)), 0.02)
              for i in range(n)]
    for f in frames:
        f.b_trav = min(f.b_trav, 1 - f.u - f.b_haz)
    return frames


def test_invariant_holds_on_raw_frame_values():
    """I1 checked against the decision frame's raw evidence, not only the recorded obligations."""
    rng = np.random.default_rng(1)
    for e in range(2000):
        frames = random_frames(rng, int(rng.integers(1, 7)))
        d = G.decide_edge(e, int(rng.integers(0, 3)), frames, CFG)
        if d.outcome != G.ACT:
            continue
        ev = next(f for f in frames if f.row == d.decision_row)
        assert ev.b_trav >= CFG.tau_act[d.tier_final] and ev.u <= CFG.tau_u and ev.conflict < CFG.kappa
        assert ev.b_haz < CFG.tau_repair
        if d.tier_final >= 1:
            assert ev.c1 == PASS


def test_missing_evidence_never_passes():
    """Without a C1 PASS (LiDAR missing or unresolved) a T1/T2 edge is never admitted, and an edge with no frames
    or with only conflicting frames is never admitted."""
    rng = np.random.default_rng(2)
    for e in range(1000):
        frames = random_frames(rng, int(rng.integers(0, 7)), c1_choices=(UNRESOLVED, FAIL))
        d = G.decide_edge(e, int(rng.integers(1, 3)), frames, CFG)
        assert d.outcome != G.ACT and d.obligations.get('O2_step', UNRESOLVED) != PASS
        for f in frames:
            f.conflict = CFG.kappa
        assert G.decide_edge(e, 0, frames, CFG).outcome != G.ACT
    assert G.decide_edge(0, 0, [], CFG).outcome == G.REPAIR
