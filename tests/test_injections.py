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


def test_injections_are_deterministic_per_seed():
    from src.corruption import map_flip
    from src.graph import MAP_TAGS
    r = np.random.default_rng(5)
    n = 300
    edges = np.repeat(np.arange(60), 5)
    y = (edges % 4 == 0).astype(int)
    x_map = np.zeros((n, len(MAP_TAGS)))
    x_map[:, 0] = 1
    tier, age = r.integers(0, 3, n), r.uniform(0, 10, n)
    a = map_flip(x_map, y, edges, tier, age, MAP_TAGS, fraction=0.5, seed=3)
    b = map_flip(x_map, y, edges, tier, age, MAP_TAGS, fraction=0.5, seed=3)
    c = map_flip(x_map, y, edges, tier, age, MAP_TAGS, fraction=0.5, seed=4)
    assert all(np.array_equal(u, v) for u, v in zip(a, b)) and not np.array_equal(a[3], c[3])
    x_cam = r.normal(0, 1, (n, 8)).astype(np.float32)
    rng_m = r.uniform(1, 12, n).astype(np.float32)
    tgt, donors = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    s1, s2 = camera_swap(x_cam, tgt, donors, rng_m, seed=1), camera_swap(x_cam, tgt, donors, rng_m, seed=1)
    assert np.array_equal(np.asarray(s1[0] if isinstance(s1, tuple) else s1),
                          np.asarray(s2[0] if isinstance(s2, tuple) else s2))
    x_l = r.normal(0, 1, (n, 26)).astype(np.float32)
    mask = np.ones((n, 3), bool)
    d1, d2 = lidar_dropout(x_l, mask, 0.3, seed=7), lidar_dropout(x_l, mask, 0.3, seed=7)
    assert all(np.array_equal(u, v) for u, v in zip(d1, d2))
    assert not np.array_equal(d1[2], lidar_dropout(x_l, mask, 0.3, seed=8)[2])
