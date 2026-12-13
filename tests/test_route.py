"""Route-level repair and handoff (src/route.py) on a small hand-made graph."""
from types import SimpleNamespace as NS

import numpy as np

from src import route as R
from src.gate import ACT, REPAIR

# A(0,0) -0- B(10,0) -1- C(20,0)
#  |4        |6 (hazard)  |5
# D(0,10) -2- E(10,10) -3- F(20,10)
# plus a mid-edge junction: edge 7 runs (20,10)->(30,10)->(40,10); edge 8 leaves its interior vertex (30,10).
POLYS = {0: [(0, 0), (10, 0)], 1: [(10, 0), (20, 0)], 2: [(0, 10), (10, 10)], 3: [(10, 10), (20, 10)],
         4: [(0, 0), (0, 10)], 5: [(20, 0), (20, 10)], 6: [(10, 0), (10, 10)],
         7: [(20, 10), (30, 10), (40, 10)], 8: [(30, 10), (30, 20)]}
LABEL = {e: int(e == 6) for e in POLYS}


def graph():
    table = {e: {'poly': np.array(p, float), 'label': LABEL[e]} for e, p in POLYS.items()}
    return R.RouteGraph(table, POLYS)


def node(g, xy):
    return int(np.argmin(np.linalg.norm(g.xy - np.array(xy, float), axis=1)))


def test_graph_finds_mid_edge_junction():
    g = graph()
    path = g.shortest(node(g, (0, 0)), node(g, (30, 20)), set(POLYS))
    assert path is not None and path[2][-2:] == [7, 8]
    assert np.isclose(path[0], 10 + 10 + 10 + 10 + 10)         # A-B-C-F, F->(30,10), up edge 8 (or via the hazard)


def test_map_only_follows_plan_through_hidden_hazard():
    g = graph()
    s, t = node(g, (10, 0)), node(g, (10, 10))
    r = R.simulate(g, s, t, set(POLYS), {}, adaptive=False)       # the map shows edge 6 as a walkway
    assert r.outcome == 'reached' and r.edges == [6] and r.hazard_edges == [6]


def test_gate_repairs_and_replans_around_hazard():
    g = graph()
    s, t = node(g, (10, 0)), node(g, (10, 10))
    dec = {e: ACT for e in POLYS}
    dec[6] = REPAIR
    r = R.simulate(g, s, t, set(POLYS), dec)
    assert r.outcome == 'reached' and r.repairs == [6] and not r.hazard_edges and r.handoffs == 0
    assert 6 not in r.edges and np.isclose(r.length_m, 30.0) and np.isclose(r.oracle_m, 30.0)


def test_handoff_operator_admits_only_traversable_edges():
    g = graph()
    s, t = node(g, (10, 0)), node(g, (10, 10))
    dec = {e: REPAIR for e in POLYS}                               # the gate admits nothing
    r = R.simulate(g, s, t, set(POLYS), dec)
    assert r.outcome == 'reached' and r.handoffs >= 1
    assert not r.hazard_edges and 6 not in r.assisted              # the operator never admits the hazard
    assert set(r.edges) <= set(r.assisted) and not r.unadmitted    # I2: every traversed edge admitted


def test_fails_when_no_map_route():
    g = graph()
    s, t = node(g, (0, 0)), node(g, (40, 10))
    r = R.simulate(g, s, t, {0, 4}, {e: ACT for e in POLYS})
    assert r.outcome == 'failed' and r.edges == []


def test_run_routes_and_metrics():
    g = graph()
    pairs = R.sample_pairs(g, 10, 15.0, seed=0)
    assert pairs == R.sample_pairs(g, 10, 15.0, seed=0) and len(pairs) == 10
    mk = lambda out: [NS(edge=e, outcome=out(e)) for e in POLYS]
    decs = {'b0_map': mk(lambda e: ACT), 'b3_x': mk(lambda e: REPAIR if e == 6 else ACT)}
    out = R.run_routes(g, pairs, decs)
    stale = [r.pair for r in out['b0_map'] if r.hazard_edges]
    m = {p: R.route_metrics(rs, stale) for p, rs in out.items()}
    assert m['b3_x']['all']['false_admission'] == 0 and m['b3_x']['all']['repair_success'] == 1
    assert m['b3_x']['all']['i2_violations'] == 0
    if stale:
        assert m['b0_map']['stale']['false_admission'] == 1
