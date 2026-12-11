"""A3 attribution (src/attribution.py) and the map mask in ProposedFusion."""
from types import SimpleNamespace as NS

import numpy as np

from src import attribution as A
from src.gate import ACT, REPAIR
from src.graph import MAP_TAGS
from src.temporal import ProposedFusion, accumulate, op_from_ev, ev_from_op, fuse_views


def fs(*s):
    return frozenset(s)


def test_minimal_flips_takes_smallest_sets():
    outcomes = {s: REPAIR for s in A.SUBSETS}
    outcomes[fs('lidar')] = ACT
    outcomes[fs('camera', 'map')] = ACT
    outcomes[fs('lidar', 'C1')] = ACT
    assert A.minimal_flips(REPAIR, outcomes) == (1, [['lidar']])
    outcomes[fs('C1')] = ACT
    assert A.minimal_flips(REPAIR, outcomes) == (1, [['lidar'], ['C1']])


def test_no_flip_is_none():
    outcomes = {s: REPAIR for s in A.SUBSETS}
    assert A.minimal_flips(REPAIR, outcomes) == (None, [])
    assert 'lack of support' in A.statement(3, dict(outcome=REPAIR, k=None, sets=[], consistent=True))


def test_attribute_and_summary():
    dec = [NS(edge=1, outcome=REPAIR), NS(edge=2, outcome=ACT)]
    clear = {s: [NS(edge=1, outcome=ACT if 'C1' in s else REPAIR), NS(edge=2, outcome=ACT)] for s in A.SUBSETS}
    remove = {s: [NS(edge=1, outcome=REPAIR),
                  NS(edge=2, outcome=REPAIR if s & {'camera', 'lidar', 'map'} else ACT)] for s in A.SUBSETS}
    attr = A.attribute(dec, remove, clear)
    assert attr[1]['sets'] == [['C1']] and attr[1]['consistent'] and attr[1]['intervention'] == 'report_clear'
    assert attr[2]['sets'] == [['camera'], ['lidar'], ['map']] and attr[2]['intervention'] == 'remove'
    assert 'because of {C1}' in A.statement(1, attr[1]) and 'strength of' in A.statement(2, attr[2])
    s = A.summary(attr, {1: 0, 2: 1})
    assert s['consistent'] and s['not_admitted']['C1'] == 1.0 and s['false_admission']['n'] == 1


def test_masked_map_is_vacuous_in_proposed_fusion():
    rng = np.random.default_rng(0)
    n = 6
    ev = rng.gamma(2.0, 2.0, size=(n, 2, 2))
    sm = np.ones((n, 2), bool)
    x_map = np.zeros((n, len(MAP_TAGS)))
    x_map[:, MAP_TAGS.index('steps')] = 1.0                       # the map says hazard on every row
    ctx = dict(edge=np.array([0, 0, 0, 1, 1, 1]), range_m=np.array([9., 6., 3., 8., 5., 2.]),
               map_age_y=np.full(n, 1.0))
    pf = ProposedFusion(None, MAP_TAGS)
    p = dict(pf.params, lam=0.5)
    on = pf._opinions(ev, sm, x_map, ctx, p)
    off = pf._opinions(ev, sm, x_map, ctx, p, map_on=np.zeros(n, bool))
    b, u = op_from_ev(ev)
    sb, su = fuse_views(b, u, sm, 'yager')
    acc_b, acc_u = op_from_ev(accumulate(ev_from_op(sb, su), ctx['edge'], ctx['range_m'], p['lam'], p['rho']))
    assert np.allclose(off['b'], acc_b) and np.allclose(off['u'], acc_u)   # vacuous map: identity
    assert (on['b'][:, 1] > off['b'][:, 1]).all()                          # the hazard map adds hazard belief
    assert not off['mask'][:, 2].any() and on['mask'][:, 2].all()


def test_clear_map_reports_walkway():
    n = 3
    ev = np.full((n, 2, 2), 1.0)
    sm = np.ones((n, 2), bool)
    x_map = np.zeros((n, len(MAP_TAGS)))
    x_map[:, MAP_TAGS.index('steps')] = 1.0
    ctx = dict(edge=np.arange(n), range_m=np.full(n, 5.0), map_age_y=np.full(n, 30.0))
    pf = ProposedFusion(None, MAP_TAGS)
    fact = pf._opinions(ev, sm, x_map, ctx, pf.params)
    clr = pf._opinions(ev, sm, x_map, ctx, pf.params, map_clear=True)
    assert (clr['b'][:, 0] > fact['b'][:, 0]).all() and (clr['b'][:, 1] < fact['b'][:, 1]).all()
