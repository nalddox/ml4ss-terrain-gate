"""End-to-end smoke on a tiny synthetic cache: run -> receipt validates (strict) -> injected failure is caught."""
import json

import numpy as np
import yaml

from src.data import ROOT
from src.graph import MAP_TAGS
from utilities.verification.validate import validate_receipt

DIMS = (12, 26, len(MAP_TAGS))


def write_synthetic_cache(cache, seed=0, edges_per_split=12, frames_per_edge=5):
    """Hazard edges: camera/LiDAR shifted, map tag 'steps', a 0.15 m step in the C1 crop."""
    rng = np.random.default_rng(seed)
    cache.mkdir(parents=True)
    arrays, c1 = {}, {}
    eid = 0
    for s in ('train', 'cal', 'test'):
        rows = {k: [] for k in ('x0', 'x1', 'x2', 'y', 'edge', 'range_m', 'frame', 't', 'tier', 'pts')}
        for _ in range(edges_per_split):
            hz = int(eid % 3 == 0)
            for j in range(frames_per_edge):
                rows['x0'].append(rng.normal(1.5 * hz, 1, DIMS[0]))
                rows['x1'].append(rng.normal(1.5 * hz, 1, DIMS[1]))
                m = np.zeros(DIMS[2])
                m[MAP_TAGS.index('steps' if hz else 'footway')] = 1
                rows['x2'].append(m)
                rows['y'].append(hz)
                rows['edge'].append(eid)
                rows['range_m'].append(10.0 - 2 * j)
                rows['frame'].append(eid * 10 + j)
                rows['t'].append(1.7e9 + eid * 10 + j)
                rows['tier'].append(2 if hz else 0)
                xs, ys = np.meshgrid(np.linspace(-1.5, 1.5, 60), np.linspace(-0.5, 0.5, 10))   # strip on the edge
                z = np.where(xs > 0, 0.15, 0.0) if hz else 0 * xs
                rows['pts'].append(np.stack([xs.ravel(), ys.ravel(), z.ravel() + rng.normal(0, 0.005, xs.size)],
                                            1).astype(np.float16))
            eid += 1
        n = len(rows['y'])
        for m in range(3):
            arrays[f'{s}_x{m}'] = np.asarray(rows[f'x{m}'], np.float32)
        arrays[f'{s}_mask'] = np.ones((n, 3), bool)
        arrays[f'{s}_y'] = np.asarray(rows['y'], np.int64)
        arrays[f'{s}_edge'] = np.asarray(rows['edge'], np.int64)
        arrays[f'{s}_range_m'] = np.asarray(rows['range_m'], np.float32)
        arrays[f'{s}_location'] = np.zeros(n, np.int64)
        arrays[f'{s}_map_age_y'] = np.full(n, 3.0, np.float32)
        arrays[f'{s}_osm_tier'] = np.asarray(rows['tier'], np.int64)
        arrays[f'{s}_frame'] = np.asarray(rows['frame'], np.int64)
        arrays[f'{s}_t'] = np.asarray(rows['t'], np.float64)
        arrays[f'{s}_bearing_deg'] = np.zeros(n, np.float32)
        arrays[f'{s}_hazard_kind'] = np.asarray(rows['y'], np.int64)
        arrays[f'{s}_cam_projected'] = np.ones(n, bool)
        c1[f'{s}_points'] = np.concatenate(rows['pts'])
        c1[f'{s}_offsets'] = np.concatenate([[0], np.cumsum([len(q) for q in rows['pts']])]).astype(np.int64)
    np.savez(cache / 'features.npz', **arrays)
    np.savez(cache / 'c1_points.npz', **c1)
    (cache / 'metadata.json').write_text(json.dumps(dict(
        views=['camera', 'lidar', 'map'], input_dims=list(DIMS), classes=['traversable', 'hazard'],
        splits=['train', 'cal', 'test'], map_tags=MAP_TAGS)))


def smoke_cfg(tmp_path):
    cfg = yaml.safe_load((ROOT / 'config' / 'smoke.yaml').read_text())
    cfg['data']['cache_dir'] = str(tmp_path / 'cache')
    cfg['out'] = str(tmp_path / 'out')
    cfg['receipt_copy'] = None
    cfg['graph']['max_edges'] = None
    cfg['fusion']['epochs'] = 30
    cfg_path = tmp_path / 'smoke.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg))
    return cfg, cfg_path


def test_smoke_end_to_end(tmp_path):
    from src.run import run
    write_synthetic_cache(tmp_path / 'cache')
    cfg, cfg_path = smoke_cfg(tmp_path)
    results = run(cfg, cfg_path)
    receipt = json.loads((tmp_path / 'out' / 'receipt.json').read_text())
    assert validate_receipt(receipt, strict=True) == []
    assert any('map_flip' in f for f in receipt['failures_injected'])
    assert any(not c['passed'] for c in receipt['checker_results'])
    assert any(g['outcome'] != 'act' for g in receipt['action_gates'])
    compute = json.loads((tmp_path / 'out' / 'compute.json').read_text())
    assert compute['peak_rss_mb'] > 0 and not compute['gpu_used']
    pol = results['seeds']['0']['policy']
    for cond in ('none', 'map_flip'):
        assert pol[cond]['b3_tmc']['invariant_violations'] == 0
        assert pol[cond]['b3_tmc']['false_admission'] == 0.0       # C1 sees every synthetic step
    # the stale map fools the map-only route on every flipped hazard edge
    assert pol['map_flip']['b0_map']['false_admission'] == 1.0
    assert pol['map_flip']['b3_tmc']['failure_detection'] == 1.0
    # adversarial (stale map + flat-sidewalk camera): LiDAR and C1 still see every synthetic step
    for p in ('b3_tmc', 'b3_proposed'):
        assert pol['adversarial'][p]['false_admission'] == 0.0 and pol['adversarial'][p]['invariant_violations'] == 0
        assert pol['missing_lidar'][p]['invariant_violations'] == 0
    assert any(f.startswith('adversarial') for f in receipt['failures_injected'])
    assert any(f.startswith('missing_lidar') for f in receipt['failures_injected'])


def test_receipt_fail_closed_rules(tmp_path):
    """An 'act' whose obligations are not met must be rejected by the strict validator."""
    from src.run import run
    write_synthetic_cache(tmp_path / 'cache')
    cfg, cfg_path = smoke_cfg(tmp_path)
    cfg['injections'] = ['none']
    run(cfg, cfg_path)
    receipt = json.loads((tmp_path / 'out' / 'receipt.json').read_text())
    gate = receipt['action_gates'][0]
    gate['outcome'], gate['obligations_met'] = 'act', False
    assert any('fail-closed' in e for e in validate_receipt(receipt, strict=True))
