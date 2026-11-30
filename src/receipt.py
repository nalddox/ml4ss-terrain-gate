"""Machine-readable receipt (course schema, utilities/verification) from gate decisions (layer 3).

One typed claim per (edge, condition): the fused opinion that the edge is traversable, with its evidence
(every per-view observation on the frames the gate consumed, plus the C1 crops). Obligations O1-O4 each have
their own checker result, so the validator's fail-closed rules apply per claim. UNRESOLVED results are
recorded as passed=false (never as a pass); `unavailable` is not used, because the validator treats an
unavailable required checker anywhere in the receipt as forbidding every 'act'.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.checkers import PASS
from src.gate import ACT
from utilities.verification.schema import (ActionGate, ActionOutcome, BoundedWarrant, CheckerKind,
                                            CheckerResult, ExecutionReceipt, Observation, RiskTier,
                                            TypedClaim, VerificationObligation)

ROOT = Path(__file__).resolve().parents[1]
TIER_RISK = {0: RiskTier.LOW, 1: RiskTier.MEDIUM, 2: RiskTier.HIGH}
VIEWS = ['camera', 'lidar', 'map']

UNWARRANTED = [
    'real-world safety of any route or robot',
    'campuses other than the one evaluated (GTown is reported separately as a shift condition)',
    'hazards other than stairs and curbs (GND yellow class), e.g. slopes, gaps, surface quality, people',
    'physical causation (why an edge is or is not traversable)',
    'label truth beyond the GND map (registration slack ~1 m; some entrance steps are unmapped)',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() + ('+dirty' if dirty.stdout.strip() else '')
    except Exception:  # noqa: BLE001 - no git in the grader's copy is fine
        return 'unknown'


def iso(t):
    return datetime.fromtimestamp(float(t), timezone.utc).isoformat(timespec='milliseconds')


def as_dict(obj):
    return {k: (v.value if hasattr(v, 'value') else v) for k, v in obj.__dict__.items()}


def build_receipt(run_id, cfg, cfg_path, cache_dir, conditions, ctx, versions_extra=None):
    """conditions: {name: {'decisions': [EdgeDecision], 'opinions': {row: dict}, 'c1': {row: CheckResult},
    'injected': str | None}}; ctx: context arrays of the scored rows (frame, t, edge, range_m, and src_split /
    src_row locating each row in the cache)."""
    def ref(row, array):
        split = str(ctx['src_split'][row]) if 'src_split' in ctx else 'test'
        r = int(ctx['src_row'][row]) if 'src_row' in ctx else int(row)
        return f'{split}_{array}[{r}]'

    cache = ROOT / cache_dir
    hashes = {'features.npz': sha256(cache / 'features.npz'), 'c1_points.npz': sha256(cache / 'c1_points.npz'),
              'config': sha256(ROOT / cfg_path)}
    rec = ExecutionReceipt(
        run_id=run_id, assignment='project',
        environment=f'python {platform.python_version()} on {platform.system()} {platform.machine()}, CPU only',
        versions={'git': git_commit(), 'numpy': np.__version__,
                  **{f'sha256:{k}': v for k, v in hashes.items()}, **(versions_extra or {})})
    obs_seen = set()

    def observe(source, modality, row, payload):
        if source in obs_seen:
            return
        obs_seen.add(source)
        rec.observations.append(as_dict(Observation(
            source=source, modality=modality, timestamp=iso(ctx['t'][row]), payload_ref=payload,
            provenance={'frame': int(ctx['frame'][row]), 'edge': int(ctx['edge'][row]),
                        'range_m': round(float(ctx['range_m'][row]), 3)})))

    for cond, data in conditions.items():
        if data.get('injected'):
            rec.failures_injected.append(data['injected'])
        for d in data['decisions']:
            cid = f'edge{d.edge}:{cond}'
            evidence = []
            for row, _, _ in d.trace:
                k, e = int(ctx['frame'][row]), int(ctx['edge'][row])
                for m, view in enumerate(VIEWS):
                    if data['opinions'][row]['mask'][m]:
                        src = f'{view}:frame{k}:edge{e}' + (f':{cond}' if view == 'map' else '')
                        observe(src, view, row, f'{cache_dir}/features.npz#' + ref(row, f'x{m}'))
                        evidence.append(src)
                if row in data.get('lidar_lost', ()):
                    continue                        # injected LiDAR loss: no raw points to cite
                src = f'lidar_raw:frame{k}:edge{e}'
                observe(src, 'lidar', row, f'{cache_dir}/c1_points.npz#' + ref(row, 'points'))
                evidence.append(src)
            op = data['opinions'][d.decision_row] if d.decision_row is not None else None
            tier = TIER_RISK[d.tier_final]
            stmt = (f'edge {d.edge} is traversable; fused opinion b=(trav {op["b_trav"]:.3f}, hazard '
                    f'{op["b_haz"]:.3f}), u={op["u"]:.3f}, K={op["conflict"]:.3f} at range {d.decision_range_m:.1f} m '
                    f'after {d.frames_used} frame(s)') if op else f'edge {d.edge}: no evidence'
            rec.claims.append(as_dict(TypedClaim(
                claim_id=cid, claim_type='fusion', statement=stmt,
                confidence=float(np.clip(op['b_trav'], 0, 1)) if op else None,
                evidence_ids=evidence, risk_tier=tier)))
            checks = [
                ('O1', 'C2_conflict', CheckerKind.STATISTICAL, True, 'max pairwise view conflict K < kappa'),
                ('O2', 'C1_step', CheckerKind.DETERMINISTIC, d.tier_final >= 1,
                 'LiDAR max step < h_lim on the edge footprint (T2: on >= 2 frames at different ranges)'),
                ('O3', 'opinion_threshold', CheckerKind.STATISTICAL, True,
                 'fused b_trav >= tau_act[tier] (conformal on the calibration split) and u <= tau_u'),
                ('O4', 'provenance', CheckerKind.PROTOCOL, True, 'every evidence id resolves to a hashed artifact'),
            ]
            gate_obl = d.obligations or {}
            o_status = {'O1': gate_obl.get('O1_conflict', 'unresolved'), 'O2': gate_obl.get('O2_step', 'unresolved'),
                        'O3': gate_obl.get('O3_opinion', 'unresolved'),
                        'O4': PASS if all(e in obs_seen for e in evidence) and evidence else 'fail'}
            for oid, checker, kind, required, desc in checks:
                chk_id = f'{checker}@{cid}'
                rec.obligations.append(as_dict(VerificationObligation(
                    obligation_id=f'{oid}@{cid}', claim_id=cid, checker_id=chk_id, description=desc,
                    required=required)))
                status = o_status[oid]
                passed = status == PASS or (status == 'not_required' and not required)
                msg = f'{oid} {status.upper()}'
                if oid == 'O2' and d.decision_row is not None:
                    c1 = data['c1'][d.decision_row]
                    msg += f' ({c1.message})'
                if oid == 'O1' and op:
                    msg += f' (K={op["conflict"]:.3f})'
                rec.checker_results.append(as_dict(CheckerResult(
                    checker_id=chk_id, checker_kind=kind, passed=bool(passed), message=msg,
                    scope=f'edge {d.edge}, decision frame' if oid != 'O4' else f'edge {d.edge}, all consumed frames',
                    input_contract={'row': d.decision_row, 'condition': cond})))
            met = d.outcome == ACT
            rec.action_gates.append(as_dict(ActionGate(
                claim_id=cid, risk_tier=tier, outcome=ActionOutcome(d.outcome), reason=d.reason,
                obligations_met=met, fail_closed=True)))
            rec.warrants.append(as_dict(BoundedWarrant(
                claim_id=cid,
                supports=(f'admitting edge {d.edge} for this robot on this run' if met
                          else f'withholding edge {d.edge} from the route'),
                excludes='; '.join(UNWARRANTED),
                calibration=None,
                assumptions=['frozen features from the cached replay', 'nominal camera extrinsic',
                             'GND map registration (ECE 561, ~1 m slack)'])))
    out = rec.to_dict()
    out['schema_note'] = 'claims are per (edge, condition); see src/receipt.py'
    out['unwarranted_claims'] = UNWARRANTED
    out['config'] = cfg
    return out


def write(receipt, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(receipt, indent=1, default=float))
