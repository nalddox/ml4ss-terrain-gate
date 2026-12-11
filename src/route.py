"""Route-level repair and handoff over the edge graph (layer 3; no learning).

The robot follows a route planned on the map. Each edge's gate decision (src/gate.py, out-of-fold, one per edge
per seed) is consumed when the route first enters that edge:
  Act     the edge is traversed.
  Repair  the edge is removed from the robot's map (a map patch is recorded) and the route is replanned from the
          robot's current node.
  Handoff no admissible route to the goal remains (a route-level outcome; the gate itself never returns it). The
          robot asks a human operator about the edges it has removed that lie on the shortest remaining map route;
          the operator is assumed correct (GND label): traversable edges are admitted (an assist), hazards stay
          removed, and the robot replans. If no map route remains even with every removed edge restored, the
          route fails (outcome 'failed').
B0 (map only) plans once on the map and never repairs; B2/B3 start from the same map plan.

Graph: vertices are the distinct polyline vertices of the scored edges (shared OSM nodes project to identical
coordinates, so junctions in the middle of an edge are found too); only vertices that end an edge or are shared
by two or more edges are kept as nodes, and each arc is the sub-polyline of one edge between consecutive nodes.
Only edges with a gate decision (observed, scored edges) are in the graph: an edge without frames cannot be
admitted, so it fails closed and is reported as excluded.

Metrics per policy (route_metrics): goal reached, repair success (goal reached using only GND-traversable
edges), route false admission (a GND hazard edge was traversed), handoff rate (routes with >= 1 handoff), human
assists per route, detour overhead (driven length / oracle shortest length on GND-traversable edges, successful
routes only), repairs per route, and I2 violations (an edge traversed without an Act decision or an operator
assist). Rates are also reported on stale routes: those whose
initial map plan crosses a GND hazard edge.

Limitation: decisions come from the cached approaches, so they do not depend on the direction the route takes
along an edge.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from src.gate import ACT, HANDOFF


@dataclass
class RouteResult:
    pair: int
    start: int
    goal: int
    outcome: str                      # 'reached' or 'failed' (no map route left)
    edges: list                       # traversed edge ids, in order (repeats removed)
    length_m: float
    repairs: list = field(default_factory=list)   # edge ids removed from the map en route
    planned_edges: list = field(default_factory=list)   # the initial map plan
    oracle_m: float | None = None
    hazard_edges: list = field(default_factory=list)    # traversed edges with GND label hazard
    unadmitted: list = field(default_factory=list)      # traversed edges without an Act decision or assist (I2)
    handoffs: int = 0                                   # times no admissible route remained
    assisted: list = field(default_factory=list)        # removed edges an operator confirmed traversable


class RouteGraph:
    def __init__(self, edge_table, edge_ids, labels=None, snap_dec=2):
        """edge_table: {edge id: {'poly': [K,2], ...}} (data.load_edges); edge_ids: edges to use; labels: edge ->
        GND label (default: the table's 'label')."""
        self.edges = sorted(int(e) for e in edge_ids if int(e) in edge_table)
        self.label = {e: int(labels[e] if labels is not None else edge_table[e]['label']) for e in self.edges}
        key = lambda p: (round(float(p[0]), snap_dec), round(float(p[1]), snap_dec))
        users = {}
        for e in self.edges:
            for p in edge_table[e]['poly']:
                users.setdefault(key(p), set()).add(e)
        node_of, self.xy = {}, []
        arcs = []                                          # (u, v, length, edge)
        for e in self.edges:
            poly = edge_table[e]['poly']
            ks = [key(p) for p in poly]
            cut = [i for i, k in enumerate(ks) if i in (0, len(ks) - 1) or len(users[k]) > 1]
            for a, b in zip(cut[:-1], cut[1:]):
                seg = np.linalg.norm(np.diff(poly[a:b + 1], axis=0), axis=1).sum()
                ends = []
                for i in (a, b):
                    if ks[i] not in node_of:
                        node_of[ks[i]] = len(self.xy)
                        self.xy.append(poly[i])
                    ends.append(node_of[ks[i]])
                if ends[0] != ends[1]:
                    arcs.append((ends[0], ends[1], float(seg), e))
        self.xy = np.array(self.xy)
        self.adj = [[] for _ in range(len(self.xy))]
        for u, v, w, e in arcs:
            self.adj[u].append((v, w, e))
            self.adj[v].append((u, w, e))
        self.n_arcs = len(arcs)

    def shortest(self, s, g, allowed):
        """Dijkstra from s to g over arcs whose edge is in allowed: (length, [node], [edge per hop]) or None."""
        dist, prev = {s: 0.0}, {}
        pq = [(0.0, s)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == g:
                nodes, hops = [g], []
                while nodes[-1] != s:
                    p, e = prev[nodes[-1]]
                    nodes.append(p)
                    hops.append(e)
                return d, nodes[::-1], hops[::-1]
            if d > dist.get(u, np.inf):
                continue
            for v, w, e in self.adj[u]:
                if e in allowed and d + w < dist.get(v, np.inf):
                    dist[v], prev[v] = d + w, (u, e)
                    heapq.heappush(pq, (d + w, v))
        return None

    def component(self, s, allowed):
        seen, stack = {s}, [s]
        while stack:
            u = stack.pop()
            for v, _, e in self.adj[u]:
                if e in allowed and v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen

    def hop_length(self, u, v, e):
        return min(w for x, w, f in self.adj[u] if x == v and f == e)


def sample_pairs(graph, n, min_dist_m, seed):
    """n (start, goal) node pairs, both in the largest component of the GND-traversable graph (so a safe route
    exists) and at least min_dist_m apart in a straight line."""
    safe = {e for e in graph.edges if graph.label[e] == 0}
    nodes = [u for u in range(len(graph.xy)) if any(e in safe for _, _, e in graph.adj[u])]
    best, left = set(), set(nodes)
    while left:
        c = graph.component(next(iter(left)), safe)
        left -= c
        best = max(best, c, key=len)
    cand = np.array(sorted(best))
    rng = np.random.default_rng(seed)
    pairs, tries = [], 0
    while len(pairs) < n and len(cand) >= 2 and tries < 50 * n:
        tries += 1
        s, g = rng.choice(cand, 2, replace=False)
        if np.linalg.norm(graph.xy[s] - graph.xy[g]) >= min_dist_m:
            pairs.append((int(s), int(g)))
    return pairs


def simulate(graph, s, g, map_ok, decision, adaptive=True, pair=0):
    """Walk from s to g. map_ok: edges the map admits (initial plan); decision: edge -> gate outcome (act/repair).
    adaptive=False (B0) follows the map plan without consulting decisions."""
    safe = {e for e in graph.edges if graph.label[e] == 0}
    oracle = graph.shortest(s, g, safe)
    map_ok = set(map_ok)
    blocked, confirmed_bad, admitted = set(), set(), set()
    plan = graph.shortest(s, g, map_ok)
    res = RouteResult(pair, s, g, 'failed', [], 0.0, planned_edges=list(dict.fromkeys(plan[2])) if plan else [],
                      oracle_m=oracle[0] if oracle else None)
    cur = s
    while plan is not None and cur != g:
        _, nodes, hops = plan
        replan = False
        for u, v, e in zip(nodes[:-1], nodes[1:], hops):
            if adaptive and e not in admitted:
                if decision.get(e) == ACT:
                    admitted.add(e)
                else:
                    res.repairs.append(e)          # map patch: drop the edge, replan from here
                    blocked.add(e)
                    replan = True
                    break
            if not res.edges or res.edges[-1] != e:
                res.edges.append(e)
            res.length_m += graph.hop_length(u, v, e)
            cur = v
        if not replan:
            continue
        plan = graph.shortest(cur, g, map_ok - blocked)
        while plan is None:                        # handoff: ask the operator about removed edges on the way
            via = graph.shortest(cur, g, map_ok - confirmed_bad)
            if via is None:
                break                              # no map route at all: the route fails
            res.handoffs += 1
            for e in dict.fromkeys(via[2]):
                if e in blocked:
                    blocked.discard(e)
                    if graph.label[e] == 0:
                        admitted.add(e)
                        res.assisted.append(e)
                    else:
                        confirmed_bad.add(e)
                        blocked.add(e)
            plan = graph.shortest(cur, g, map_ok - blocked)
    if cur == g:
        res.outcome = 'reached'
    traversed = list(dict.fromkeys(res.edges))
    res.hazard_edges = [e for e in traversed if graph.label[e] == 1]
    res.unadmitted = [e for e in traversed if adaptive and decision.get(e) != ACT and e not in res.assisted]
    return res


def route_metrics(results, stale_pairs=()):
    """Summary of [RouteResult] for one policy; stale_pairs: pair indices whose map plan crosses a hazard."""
    def summary(rs):
        if not rs:
            return {}
        ok = [r.outcome == 'reached' and not r.hazard_edges for r in rs]
        det = [r.length_m / r.oracle_m for r, k in zip(rs, ok) if k and r.oracle_m]
        return dict(routes=len(rs), reached=float(np.mean([r.outcome == 'reached' for r in rs])),
                    repair_success=float(np.mean(ok)), false_admission=float(np.mean([bool(r.hazard_edges) for r in rs])),
                    handoff=float(np.mean([r.handoffs > 0 for r in rs])),
                    assists_per_route=float(np.mean([len(r.assisted) for r in rs])),
                    repairs_per_route=float(np.mean([len(r.repairs) for r in rs])),
                    detour=float(np.mean(det)) if det else None,
                    failed=float(np.mean([r.outcome == 'failed' for r in rs])),
                    i2_violations=int(sum(len(r.unadmitted) for r in rs)))
    stale = set(stale_pairs)
    return dict(all=summary(results), stale=summary([r for r in results if r.pair in stale]))


def run_routes(graph, pairs, decisions_by_policy, map_policy='b0_map'):
    """{policy: [RouteResult]} for one condition and seed. decisions_by_policy: {policy: [EdgeDecision]}; the
    map's admitted edges come from the B0 decisions of the same condition (so a flipped map is planned on)."""
    dec = {p: {int(d.edge): d.outcome for d in ds} for p, ds in decisions_by_policy.items()}
    map_ok = {e for e, o in dec[map_policy].items() if o == ACT and e in graph.label}
    out = {}
    for p, d in dec.items():
        out[p] = [simulate(graph, s, g, map_ok, d, adaptive=p != map_policy, pair=j) for j, (s, g) in enumerate(pairs)]
    return out


def route_dict(r: RouteResult):
    return dict(pair=r.pair, start=r.start, goal=r.goal, outcome=r.outcome, edges=r.edges,
                length_m=round(r.length_m, 2), oracle_m=None if r.oracle_m is None else round(r.oracle_m, 2),
                repairs=r.repairs, planned_edges=r.planned_edges, hazard_edges=r.hazard_edges,
                unadmitted=r.unadmitted, handoffs=r.handoffs, assisted=r.assisted)

