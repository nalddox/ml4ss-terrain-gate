"""Location cross-validation (src/cv.py): coverage, buffers, determinism, and an end-to-end run."""
import json

import numpy as np

from src.cv import location_folds, touched_locations

BLOCK = 80.0


def synthetic(n_loc=10, edges_per_loc=4, frames=3, boundary_edge=True):
    """Edges laid out in a row of 80 m blocks; location l = block (l, 0). Every second edge of a block is a
    hazard. Optionally one extra edge sits 1 m from the border between blocks 0 and 1."""
    edges, rows = {}, dict(edge=[], location=[], range_m=[])
    y = []
    eid = 0
    for loc in range(n_loc):
        for j in range(edges_per_loc):
            x0 = loc * BLOCK + 20 + 10 * j
            edges[eid] = dict(edge=eid, block=[loc, 0], location=loc, label=int(j % 2 == 0),
                              poly=np.array([[x0, 40.0], [x0 + 5, 40.0]]))
            eid += 1
    if boundary_edge:   # in block 0, 1 m from block 1
        edges[eid] = dict(edge=eid, block=[0, 0], location=0, label=0, poly=np.array([[74.0, 40.0], [79.0, 40.0]]))
    for e in edges.values():
        for k in range(frames):
            rows['edge'].append(e['edge']); rows['location'].append(e['location']); rows['range_m'].append(10.0 - k)
            y.append(e['label'])
    ctx = {k: np.asarray(v) for k, v in rows.items()}
    return ctx, np.asarray(y), dict(block_m=BLOCK, buffer_m=3.0, edges=edges)


def test_every_edge_scored_once_and_roles_disjoint():
    ctx, y, table = synthetic()
    folds = location_folds(ctx, y, table, k=5, seed=0)
    scored = np.concatenate([ctx['edge'][f.test] for f in folds])
    assert sorted(np.unique(scored)) == sorted(table['edges'])
    for f in folds:
        assert not set(f.train) & set(f.test) and not set(f.cal) & set(f.test) and not set(f.train) & set(f.cal)
        assert f.info['test']['hazard_edges'] > 0          # hazard-balanced dealing
    tested = [set(np.unique(ctx['edge'][f.test])) for f in folds]
    assert sum(len(t) for t in tested) == len(table['edges'])   # exactly once


def test_no_train_edge_within_buffer_of_test_or_cal_block():
    ctx, y, table = synthetic()
    touched = touched_locations(table['edges'], BLOCK, 3.0)
    assert touched[max(table['edges'])] == {0, 1}             # the border edge reaches block 1
    for f in location_folds(ctx, y, table, k=5, seed=0):
        held = {int(l) for l in ctx['location'][np.concatenate([f.test, f.cal])]}
        for e in np.unique(ctx['edge'][f.train]):
            assert not touched[int(e)] & held


def test_folds_deterministic():
    ctx, y, table = synthetic()
    a = location_folds(ctx, y, table, k=5, seed=3)
    b = location_folds(ctx, y, table, k=5, seed=3)
    assert all(np.array_equal(p.test, q.test) and np.array_equal(p.train, q.train) for p, q in zip(a, b))


def test_location_cv_end_to_end(tmp_path):
    """The synthetic smoke cache, with locations and an edge table, runs under location_cv and validates."""
    from src.run import run
    from tests.test_run_smoke import smoke_cfg, write_synthetic_cache
    from utilities.verification.validate import validate_receipt
    cache = tmp_path / 'cache'
    write_synthetic_cache(cache)
    with np.load(cache / 'features.npz') as d:
        arrays = dict(d)
    table = []
    for s in ('train', 'cal', 'test'):
        arrays[f'{s}_location'] = arrays[f'{s}_edge'] % 6
    for e in np.unique(np.concatenate([arrays[f'{s}_edge'] for s in ('train', 'cal', 'test')])):
        loc = int(e % 6)
        x0 = loc * BLOCK + 10 + 2 * (e // 6)
        table.append(dict(edge=int(e), block=[loc, 0], location=loc, poly=[[x0, 40.0], [x0 + 1, 40.0]]))
    np.savez(cache / 'features.npz', **arrays)
    (cache / 'edges.json').write_text(json.dumps(dict(block_m=BLOCK, buffer_m=3.0, edges=table)))
    cfg, cfg_path = smoke_cfg(tmp_path)
    cfg['eval'] = dict(protocol='location_cv', folds=3, fold_seed=0)
    results = run(cfg, cfg_path)
    assert results['counts']['scored']['edges'] == len(table)
    receipt = json.loads((tmp_path / 'out' / 'receipt.json').read_text())
    assert validate_receipt(receipt, strict=True) == []
    assert any('#cal_x' in o['payload_ref'] or '#train_x' in o['payload_ref'] for o in receipt['observations'])
    for cond in ('none', 'map_flip'):
        assert results['seeds']['0']['policy'][cond]['b3_tmc']['invariant_violations'] == 0
        assert results['seeds']['0']['policy'][cond]['b3_tmc']['edges'] == len(table)
