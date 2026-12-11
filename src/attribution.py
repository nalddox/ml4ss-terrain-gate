"""A3 interface: per-decision attribution by counterfactual source removal through fusion + gate (layer 3).

For each edge decision of the receipt policy, the gate is rerun under an intervention on every subset of five
sources, in the direction of the other outcome (gate thresholds stay as fitted on calibration):
  admitted edges ("admitted on the strength of S"): each view in S is removed, made vacuous (masked) inside the
      trained fusion, so its evidence disappears from the fused opinion, the accumulation and K. Checkers can
      only block, so only views are intervened on.
  not-admitted edges ("not admitted because of S"): each source in S reports the edge clear:
      camera, lidar  the view's evidence on every frame is replaced by a confident traversable reading (the 95th
                     percentile of its traversable evidence on the fold's calibration rows);
      map            a fresh walkway label (age 0);
      C1             waived (treated as PASS);  C2  waived (K = 0).
The attribution is the set of smallest subsets whose intervention flips the decision (act <-> not act), e.g.
"repair because of the LiDAR view" when a clear LiDAR reading alone would have admitted the edge. If no subset
flips it (for a not-admitted edge: even all five sources reporting clear would not admit it, e.g. too few frames
for the tier's obligations), the query has no source-level answer and is recorded as a 'deferred' claim.

This is counterfactual through the model (what this fusion and gate would have done), not physical causation;
the receipt's UNWARRANTED list says so.
"""
from __future__ import annotations

import itertools

import numpy as np

from src.gate import ACT

SOURCES = ('camera', 'lidar', 'map', 'C1', 'C2')
VIEW_INDEX = {'camera': 0, 'lidar': 1, 'map': 2}
SUBSETS = [frozenset(c) for k in range(len(SOURCES) + 1) for c in itertools.combinations(SOURCES, k)]


def view_part(subset):
    """Sorted view indices removed by a subset (the key of the ablated predictions)."""
    return tuple(sorted(VIEW_INDEX[s] for s in subset if s in VIEW_INDEX))


def admitted(outcome):
    return outcome == ACT


def minimal_flips(factual, outcomes):
    """factual: outcome; outcomes: {subset: outcome}. Returns (k, [sorted source lists]) for the smallest
    subsets whose removal flips admission, or (None, []) if none does."""
    flips = [s for s, o in outcomes.items() if s and admitted(o) != admitted(factual)]
    if not flips:
        return None, []
    k = min(len(s) for s in flips)
    sets = [sorted(s, key=SOURCES.index) for s in flips if len(s) == k]
    return k, sorted(sets, key=lambda st: [SOURCES.index(x) for x in st])


def attribute(decisions, cf_remove, cf_clear):
    """decisions: factual [EdgeDecision]; cf_remove / cf_clear: {subset: [EdgeDecision]} over the same edges
    (removal is used for admitted edges, 'report clear' for the others). Returns
    {edge: dict(outcome, intervention, k, sets, consistent)}; consistent: intervening on nothing reproduces the
    factual outcome."""
    rem = {s: {d.edge: d.outcome for d in ds} for s, ds in cf_remove.items()}
    clr = {s: {d.edge: d.outcome for d in ds} for s, ds in cf_clear.items()}
    out = {}
    for d in decisions:
        by = rem if admitted(d.outcome) else clr
        outcomes = {s: by[s][d.edge] for s in SUBSETS if s in by and (not admitted(d.outcome) or s <= set(VIEW_INDEX))}
        k, sets = minimal_flips(d.outcome, outcomes)
        out[int(d.edge)] = dict(outcome=d.outcome, intervention='remove' if admitted(d.outcome) else 'report_clear',
                                k=k, sets=sets,
                                consistent=outcomes.get(frozenset()) == d.outcome)
    return out


def statement(edge, a):
    alts = ' or '.join('{' + ', '.join(s) + '}' for s in a['sets'])
    if admitted(a['outcome']):
        if not a['sets']:
            return f'edge {edge} admitted; removing no set of views would withhold it'
        return (f'edge {edge} admitted on the strength of {alts}: without it the edge would not have been admitted '
                '(through this fusion and gate)')
    if not a['sets']:
        return (f'edge {edge} not admitted ({a["outcome"]}); even with every source reporting it clear it would not be '
                'admitted (withheld for lack of support, e.g. too few frames for the tier), so no source is to blame')
    return (f'edge {edge} not admitted ({a["outcome"]}) because of {alts}: had it reported the edge clear, the edge '
            'would have been admitted (through this fusion and gate)')


def summary(attr, labels):
    """Share of decisions attributed to each source (it appears in a minimal flipping set), split by outcome and,
    for admissions, by GND label (an admitted hazard = false admission)."""
    def share(items):
        n = len(items)
        res = dict(n=n)
        if not n:
            return res
        for s in SOURCES:
            res[s] = float(np.mean([any(s in st for st in a['sets']) for a in items]))
        res['single_source'] = float(np.mean([a['k'] == 1 for a in items]))
        res['none'] = float(np.mean([not a['sets'] for a in items]))
        return res
    items = list(attr.items())
    return dict(
        consistent=bool(all(a['consistent'] for _, a in items)),
        not_admitted=share([a for _, a in items if not admitted(a['outcome'])]),
        admitted=share([a for _, a in items if admitted(a['outcome'])]),
        false_admission=share([a for e, a in items if admitted(a['outcome']) and labels.get(e) == 1]))
