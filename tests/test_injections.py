"""Failure injections (src/corruption.py): adversarial camera swap and LiDAR dropout."""
import numpy as np

from src.corruption import camera_swap, lidar_dropout

rng = np.random.default_rng(0)


def test_camera_swap_uses_traversable_rows_at_similar_range():
    n = 60
    y = (np.arange(n) % 3 == 0).astype(int)
    x = rng.normal(0, 1, (n, 8)).astype(np.float32)
    range_m = rng.uniform(1, 12, n)
    targets, donors = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out, used = camera_swap(x, targets, donors, range_m, k=3, seed=1)
    assert np.array_equal(out[donors], x[donors])                       # only target rows change
    assert set(used) <= set(donors) and np.array_equal(out[targets], x[used])
    for i, d in zip(targets, used):                                     # donor is among the 3 nearest in range
        gaps = np.sort(np.abs(range_m[donors] - range_m[i]))
        assert abs(range_m[d] - range_m[i]) <= gaps[2] + 1e-12
    again, _ = camera_swap(x, targets, donors, range_m, k=3, seed=1)
    assert np.array_equal(out, again)                                   # deterministic


def test_lidar_dropout_is_label_independent_and_masks_view():
    n = 4000
    y = (np.arange(n) % 5 == 0)
    x = rng.normal(0, 1, (n, 26)).astype(np.float32)
    mask = np.ones((n, 3), bool)
    xl, m, dropped = lidar_dropout(x, mask, fraction=0.5, seed=2)
    assert abs(dropped.mean() - 0.5) < 0.05
    assert abs(dropped[y].mean() - dropped[~y].mean()) < 0.06
    assert (xl[dropped] == 0).all() and np.array_equal(xl[~dropped], x[~dropped])
    assert not m[dropped, 1].any() and m[:, [0, 2]].all()
