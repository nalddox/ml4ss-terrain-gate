"""C1 step-height and C2 conflict checkers on synthetic point sets."""
import numpy as np

from src.checkers import FAIL, PASS, UNRESOLVED, c1_step_height, c2_conflict


def grid(n_side=30, extent=3.0, z=lambda x, y: 0 * x, noise=0.005, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.linspace(0, extent, n_side), np.linspace(-0.5, 0.5, n_side // 3))
    x, y = xs.ravel(), ys.ravel()
    return np.stack([x, y, z(x, y) + rng.normal(0, noise, x.size)], 1)


def test_flat_ground_passes():
    p = grid()
    r = c1_step_height(p, len(p), h_lim=0.05, n_min=100)
    assert r.status == PASS and r.value < 0.05


def test_tilted_ramp_passes():
    p = grid(z=lambda x, y: 0.08 * x)            # ~4.6 deg slope, no step
    assert c1_step_height(p, len(p), n_min=100).status == PASS


def test_curb_fails():
    p = grid(z=lambda x, y: np.where(x > 1.5, 0.15, 0.0))
    r = c1_step_height(p, len(p), h_lim=0.05, n_min=100)
    assert r.status == FAIL and 0.1 < r.value < 0.2


def test_stairs_fail():
    p = grid(z=lambda x, y: 0.15 * np.floor(x / 0.33))
    assert c1_step_height(p, len(p), n_min=100).status == FAIL


def test_sparse_is_unresolved_never_pass():
    p = grid()
    padded = np.zeros((512, 3))
    padded[:50] = p[:50]
    r = c1_step_height(padded, 50, n_min=200)
    assert r.status == UNRESOLVED and r.value is None


def test_deterministic():
    p = grid(z=lambda x, y: np.where(x > 1.5, 0.07, 0.0), seed=3)
    assert c1_step_height(p, len(p), n_min=100, seed=1).value == c1_step_height(p, len(p), n_min=100, seed=1).value


def test_c2():
    assert c2_conflict(0.1, kappa=0.5).status == PASS
    assert c2_conflict(0.5, kappa=0.5).status == UNRESOLVED
    assert c2_conflict(float('nan')).status == UNRESOLVED
