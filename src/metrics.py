"""Task-performance and policy-behaviour metrics (reported separately, per the RFP)."""
from __future__ import annotations

import math

import numpy as np

from src.calibration import compute_ece, compute_nll, reliability_bins
from src.checkers import FAIL, PASS, UNRESOLVED
from src.gate import ACT, REPAIR


def auroc(score, positive):
    """Rank-based AUROC (ties averaged); nan if one class is absent."""
    s, p = np.asarray(score, dtype=np.float64), np.asarray(positive).astype(bool)
    n_pos, n_neg = p.sum(), (~p).sum()
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[p].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def wilson(k, n, z=1.96):
    if n == 0:
        return [float('nan'), float('nan')]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


COVERAGE = np.round(np.linspace(0.05, 1.0, 20), 2)


def risk_coverage(p, y):
    """Selective prediction: rows sorted by confidence (max probability); error rate among the most confident
    fraction c of rows for each c in COVERAGE, and the area under the risk-coverage curve (AURC, lower is better)."""
    order = np.argsort(-p.max(1), kind='stable')
    err = (p.argmax(1) != y)[order].astype(np.float64)
    cum = np.cumsum(err) / np.arange(1, len(err) + 1)
    risk = [float(cum[max(int(np.ceil(c * len(err))) - 1, 0)]) for c in COVERAGE]
    return risk, float(cum.mean())


def task_metrics(probs, labels, hazard_kind=None):
    """Row-level task metrics. hazard_kind (0 none, 1 curb, 2 stairs) adds AUROC for stairs and for curbs, each
    against the traversable rows."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1)
    p = p / p.sum(1, keepdims=True)
    y = np.asarray(labels)
    pred = p.argmax(1)
    tp, fp, fn = ((pred == 1) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum()
    risk, aurc = risk_coverage(p, y)
    out = dict(ece=float(compute_ece(p, y)), nll=float(compute_nll(p, y)), auroc=auroc(p[:, 1], y == 1),
               hazard_f1=float(2 * tp / max(2 * tp + fp + fn, 1)), accuracy=float((pred == y).mean()), aurc=aurc,
               risk_coverage=risk,
               reliability=[dict(confidence=r['confidence'], accuracy=r['accuracy'], count=int(r['count']))
                            for r in reliability_bins(p, y, 10)])
    if hazard_kind is not None:
        k = np.asarray(hazard_kind)
        for name, code in (('stairs', 2), ('curb', 1)):
            sel = (y == 0) | (k == code)
            if (k[sel] == code).any():
                out[f'auroc_{name}'] = auroc(p[sel, 1], k[sel] == code)
    return out


def c1_summary(c1, labels, ctx):
    status = np.array([c.status for c in c1])
    y = np.asarray(labels)
    out = dict(rows=int(len(status)), resolved=float((status != UNRESOLVED).mean()))
    for name, sel in (('hazard', y == 1), ('traversable', y == 0)):
        n = int(sel.sum())
        out[name] = dict(rows=n, fail=float((status[sel] == FAIL).mean()) if n else None,
                         passed=float((status[sel] == PASS).mean()) if n else None,
                         unresolved=float((status[sel] == UNRESOLVED).mean()) if n else None)
    near = np.asarray(ctx['range_m']) <= 5
    out['resolved_within_5m'] = float((status[near] != UNRESOLVED).mean()) if near.any() else None
    return out


def decision_dict(d):
    return dict(edge=d.edge, outcome=d.outcome, reason=d.reason, tier_initial=d.tier_initial,
                tier_final=d.tier_final, frames_used=d.frames_used, decision_range_m=d.decision_range_m,
                obligations=d.obligations, c2_flagged=d.c2_flagged)


def policy_metrics(decisions, ctx, labels):
    """Edge-level policy behaviour. False admission = act on a hazard edge; unnecessary rejection = a
    traversable edge not admitted (repair); exhausted = not admitted only because frames ran out."""
    edge_label = {}
    for e, y in zip(ctx['edge'], labels):
        edge_label[int(e)] = int(y)
    flipped = set(np.unique(ctx['edge'][ctx['flipped']]).tolist()) if 'flipped' in ctx else set()
    haz = [d for d in decisions if edge_label[d.edge] == 1]
    trav = [d for d in decisions if edge_label[d.edge] == 0]
    fa = sum(d.outcome == ACT for d in haz)
    fr = sum(d.outcome != ACT for d in trav)
    exhausted = sum(d.outcome == REPAIR and 'no closer evidence' in d.reason for d in trav)
    acted = [d for d in decisions if d.outcome == ACT]
    used = [d.frames_used for d in decisions if d.frames_used]
    ranges = [d.decision_range_m for d in decisions if d.decision_range_m is not None and 'no closer' not in d.reason]
    out = dict(edges=len(decisions), hazard_edges=len(haz), traversable_edges=len(trav),
               false_admission=fa / len(haz) if haz else None, false_admission_k=fa,
               false_admission_wilson95=wilson(fa, len(haz)),
               unnecessary_rejection=fr / len(trav) if trav else None, unnecessary_rejection_k=fr,
               rejected_by_exhaustion=exhausted / len(trav) if trav else None,
               act_rate=len(acted) / len(decisions) if decisions else None,
               mean_frames_used=float(np.mean(used)) if used else None,
               deferred_at_least_once=float(np.mean([u > 1 for u in used])) if used else None,
               median_decision_range_m=float(np.median(ranges)) if ranges else None,
               invariant_violations=sum(1 for d in acted
                                        if any(v not in ('pass', 'not_required') for v in d.obligations.values())
                                        and d.obligations))
    # checker coverage: required obligations resolved (pass or fail, not unresolved) at the decision frame
    req = [v for d in decisions if d.obligations for v in d.obligations.values() if v != 'not_required']
    if req:
        out['checker_coverage'] = float(np.mean([v in ('pass', 'fail') for v in req]))
    # unnecessary deferral: traversable edges on which the gate deferred at least once
    if trav and any(d.frames_used for d in trav):
        out['unnecessary_deferral'] = float(np.mean([d.frames_used > 1 for d in trav]))
    if acted and any(d.obligations for d in acted):
        need_c1 = [d for d in acted if d.tier_final >= 1]
        out['acted_t1plus_with_c1_pass'] = (sum(d.obligations.get('O2_step') == 'pass' for d in need_c1) / len(need_c1)
                                            if need_c1 else None)
    if flipped:
        fd = [d for d in decisions if d.edge in flipped]
        out['flipped_edges'] = len(fd)
        out['failure_detection'] = sum(d.outcome != ACT for d in fd) / len(fd)
        out['flipped_flagged_by_c2'] = sum(d.c2_flagged for d in fd) / len(fd)
        out['flipped_escalated_to_t2'] = sum(d.tier_final > d.tier_initial for d in fd) / len(fd)
    return out
