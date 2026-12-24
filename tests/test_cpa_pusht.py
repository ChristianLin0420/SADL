import numpy as np
from experiments.cpa_pusht.analysis import choose
from experiments.cpa_pusht.train import history, masks
from experiments.cpa_pusht.score import travel_reference, switch, projection
from mh_peira_svreg.adaptive import branches


def test_reference_never_excluded():
    rng = np.random.default_rng(140)
    cost = rng.normal(size=(50, 32))
    move = rng.uniform(size=cost.shape)
    ref = rng.integers(32, size=50)
    c, allowed = choose(cost, move, ref, True)
    assert allowed[np.arange(50), ref].all()
    assert (move[np.arange(50), c] <= move[np.arange(50), ref]).all()
    assert np.array_equal(choose(cost, move, ref, False)[0], cost.argmin(-1))


def test_history_strictly_precedes():
    u = np.arange(14).reshape(1, 7, 2)
    assert history(u).shape == (1, 5, 4)
    for i, t in enumerate(history(u)[0]):
        assert np.array_equal(t, u[0, i : i + 2].ravel())


def test_population_proxy():
    rng = np.random.default_rng(5)
    obs = rng.normal(size=(80, 8, 192))
    u = rng.normal(size=(80, 7, 2))
    models = masks(obs, u)
    assert models["CPA"][1]["weak"] >= models["spectral"][1]["weak"] - 1.0e-6
    for m, a in models.values():
        assert a["leak"] < 0.100001 and np.linalg.eigvalsh(m).min() >= -1e-7
        assert np.trace(m) <= 2.00001


def test_no_goal_leakage_into_dynamics():
    rng = np.random.default_rng(12)
    z = rng.normal(size=(1283, 8, 16))
    act = rng.normal(size=(1283, 7, 2))
    bank = rng.normal(size=(3, 32, 5, 2))
    q = projection(z[:512])[1]

    def calc():
        return switch(z, act, bank, q), travel_reference(z, act, bank)

    (a, p, g), ref = calc()
    z[-3:, -1] += 7.0
    (b, r, k), other = calc()
    assert (
        np.allclose(g, k)
        and np.array_equal(p["reg"], r["reg"])
        and np.array_equal(ref, other)
    )
    assert not np.allclose(a["switch"], b["switch"])
