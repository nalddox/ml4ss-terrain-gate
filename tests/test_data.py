"""Round trip of the cached-feature contract in src/data.py."""
import json

import numpy as np
import pytest

from src import data


def write_cache(root, n=8, dims=(5, 4, 3)):
    cache = root / 'cache'
    cache.mkdir()
    arrays = {}
    for m, d in enumerate(dims):
        arrays[f'train_x{m}'] = np.random.default_rng(m).normal(size=(n, d)).astype(np.float32)
    arrays['train_mask'] = np.ones((n, 3), bool)
    arrays['train_y'] = np.arange(n) % 2
    arrays['train_edge'] = np.arange(n)
    arrays['train_range_m'] = np.linspace(25, 3, n).astype(np.float32)
    arrays['train_map_age_y'] = np.full(n, 5.0, np.float32)
    np.savez(cache / 'features.npz', **arrays)
    (cache / 'metadata.json').write_text(json.dumps(
        {'views': ['camera', 'lidar', 'map'], 'input_dims': list(dims),
         'classes': ['traversable', 'hazard'], 'splits': ['train']}))
    return cache


def test_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    write_cache(tmp_path)
    x, mask, y, context, meta = data.load_split('train', 'cache', limit=5)
    assert [t.shape for t in x] == [(5, 5), (5, 4), (5, 3)]
    assert mask.shape == (5, 3) and y.tolist() == [0, 1, 0, 1, 0]
    assert set(context) == {'edge', 'range_m', 'map_age_y'} and meta['views'][0] == 'camera'
    with pytest.raises(ValueError):
        data.load_split('test', 'cache')


def test_single_pass_rows():
    # edge 0: pass A (t 0, 0.5, 1.0) interleaved by range with pass B (t 700, 700.5); edge 1: one pass
    ctx = {'edge': np.array([0, 0, 0, 0, 0, 1, 1]),
           't': np.array([0.0, 700.0, 0.5, 700.5, 1.0, 5.0, 5.5]),
           'range_m': np.array([10.0, 9.5, 9.0, 8.5, 8.0, 6.0, 5.0])}
    assert data.pass_ids(ctx).tolist() == [0, 1, 0, 1, 0, 0, 0]
    assert data.single_pass_rows(ctx, 'longest').tolist() == [0, 2, 4, 5, 6]
    ctx['t'] = np.array([700.0, 0.0, 700.5, 0.5, 701.0, 5.0, 5.5])     # longer pass is now the later one
    assert data.single_pass_rows(ctx, 'longest').tolist() == [0, 2, 4, 5, 6]
    assert data.single_pass_rows(ctx, 'first').tolist() == [1, 3, 5, 6]
    with pytest.raises(ValueError):
        data.single_pass_rows(ctx, 'random')
