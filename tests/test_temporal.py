"""Proposed fusion pieces (src/temporal.py, fusion.yager_combine / SensorEvidence): invariants."""
import numpy as np
import torch

from src.fusion import SensorEvidence, combine_opinions, yager_combine
from src.graph import MAP_TAGS
from src.temporal import (DSFixed, ProposedFusion, TMCCalibrated, accumulate, combine, map_opinion, op_from_ev)

rng = np.random.default_rng(0)


def random_opinions(n=50):
    b, u = op_from_ev(rng.gamma(1.0, 3.0, (n, 2)))
    return b, u


def test_combination_rules_keep_mass_and_vacuous_identity():
    b1, u1 = random_opinions()
    b2, u2 = random_opinions()
    for rule in ('yager', 'dempster'):
        b, u, _ = combine(b1, u1, b2, u2, rule)
        assert np.allclose(b.sum(1) + u, 1) and (b >= 0).all() and (u >= 0).all()
        bv, uv, c = combine(b1, u1, np.zeros_like(b1), np.ones_like(u1), rule)
        assert np.allclose(bv, b1) and np.allclose(uv, u1) and np.allclose(c, 0)


def test_yager_moves_conflict_to_uncertainty():
    b1, u1 = np.array([[0.9, 0.0]]), np.array([0.1])
    b2, u2 = np.array([[0.0, 0.9]]), np.array([0.1])
    _, u_d, _ = combine(b1, u1, b2, u2, 'dempster')
    _, u_y, c = combine(b1, u1, b2, u2, 'yager')
    assert np.isclose(c[0], 0.81) and np.isclose(u_y[0], 0.01 + 0.81) and u_y[0] > u_d[0]
    # torch version agrees with numpy
    tb, tu, tc = yager_combine(*(torch.tensor(a) for a in (b1, u1, b2, u2)))
    assert np.allclose(tu.numpy(), u_y) and np.allclose(tc.numpy(), c)
    db, du, _ = combine_opinions(*(torch.tensor(a) for a in (b1, u1, b2, u2)))
    assert np.allclose(du.numpy(), u_d)


def test_map_opinion_never_dogmatic_and_age_adds_uncertainty_only():
    x = np.zeros((3, len(MAP_TAGS)), np.float32)
    x[0, MAP_TAGS.index('footway')] = 1
    x[1, MAP_TAGS.index('steps')] = 1
    x[2, MAP_TAGS.index('other')] = 1
    young_b, young_u = map_opinion(x, np.array([0.5] * 3), MAP_TAGS, 0.95, 5.0)
    old_b, old_u = map_opinion(x, np.array([20.0] * 3), MAP_TAGS, 0.95, 5.0)
    assert (young_u > 0).all() and np.allclose(young_b.sum(1) + young_u, 1)
    assert young_b[0, 0] > 0 and young_b[0, 1] == 0 and young_b[1, 1] > 0 and young_u[2] == 1
    assert (old_u >= young_u).all() and (old_b[:, 1] <= young_b[:, 1]).all()   # age never adds hazard belief


def test_accumulate_matches_loop_and_is_far_to_near():
    edge = np.array([3, 3, 3, 1, 1, 7])
    rng_m = np.array([4.0, 9.0, 6.0, 2.0, 5.0, 3.0])
    e = rng.gamma(1.0, 1.0, (6, 2))
    out = accumulate(e, edge, rng_m, lam=0.5, rho=4.0)
    for i in range(6):
        sel = (edge == edge[i]) & (rng_m >= rng_m[i])
        want = (0.5 * np.exp(-rng_m[sel] / 4.0)[:, None] * e[sel]).sum(0)
        assert np.allclose(out[i], want)


def _toy(n=120):
    """Two sensor views + map; hazard rows have shifted features and a 0.2 m jump in the raw descriptor."""
    y = (np.arange(n) % 4 == 0).astype(np.int64)
    x0 = torch.tensor(rng.normal(0, 1, (n, 6)) + 1.5 * y[:, None], dtype=torch.float32)
    x1 = np.zeros((n, 26), np.float32)
    x1[:, 23] = 0.2 * y
    x2 = np.zeros((n, len(MAP_TAGS)), np.float32)
    x2[np.arange(n), np.where(y == 1, MAP_TAGS.index('steps'), MAP_TAGS.index('footway'))] = 1
    x = [x0, torch.tensor(x1), torch.tensor(x2)]
    mask = torch.ones((n, 3), dtype=torch.bool)
    ctx = dict(edge=np.arange(n) // 4, range_m=10.0 - (np.arange(n) % 4) * 2.0, map_age_y=np.full(n, 3.0))
    return x, mask, torch.tensor(y), ctx


def test_posthoc_methods_produce_valid_opinions():
    from src.fusion import EvidentialFusion
    from src.train import train_model
    x, mask, y, ctx = _toy()
    cfg = dict(seed=0, lr=0.01, epochs=20, batch_size=32, kl_anneal_epochs=5)
    heads = SensorEvidence([6, 26, len(MAP_TAGS)], 2, 8)
    train_model(heads, x, mask, y, cfg)
    tmc = EvidentialFusion([6, 26, len(MAP_TAGS)], 2, 8)
    train_model(tmc, x, mask, y, cfg)
    methods = [ProposedFusion(heads, MAP_TAGS), ProposedFusion(heads, MAP_TAGS, temporal=False),
               ProposedFusion(heads, MAP_TAGS, rule='dempster'), TMCCalibrated(tmc), DSFixed(MAP_TAGS)]
    for m in methods:
        m.fit(x, mask, x, ctx, y.numpy())
        o = m.rows(x, mask, x, ctx)
        assert np.allclose(o['b'].sum(1) + o['u'], 1, atol=1e-6) and (o['u'] > 0).all()
        assert np.allclose(o['probs'].sum(1), 1) and o['mask'].shape == (len(y), 3)
        assert ((o['conflict'] >= 0) & (o['conflict'] <= 1)).all()
    p = methods[0].params
    assert p['r_max'] < 1 and len(p['T']) == 2
    ds = methods[-1].rows(x, mask, x, ctx)
    assert (ds['probs'][y.numpy() == 1, 1] > 0.5).all()      # hand-set masses: jump + steps tag -> hazard


def test_map_flip_age_is_not_a_label_leak():
    """Every row gets the injected age, so age carries no information about which edges were flipped."""
    from src.corruption import map_flip
    n = 40
    y = (np.arange(n) % 4 == 0).astype(np.int64)
    edges = np.arange(n) // 2
    x = np.zeros((n, len(MAP_TAGS)), np.float32)
    x[:, MAP_TAGS.index('footway')] = 1
    age = rng.uniform(0, 10, n)
    _, _, new_age, flipped = map_flip(x, y, edges, np.zeros(n, np.int64), age, MAP_TAGS, fraction=0.5, age_y=8.0)
    assert len(flipped) and np.all(new_age == 8.0)
    _, _, kept, _ = map_flip(x, y, edges, np.zeros(n, np.int64), age, MAP_TAGS, fraction=0.5, age_y=None)
    assert np.array_equal(kept, age)
