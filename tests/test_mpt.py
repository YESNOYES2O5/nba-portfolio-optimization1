import numpy as np
import pandas as pd
from mpt import core, interactions as ix, viz


def returns(rows=80, assets=6, seed=0):
    return pd.DataFrame(np.random.default_rng(seed).normal(10, 3, (rows, assets)))


def test_optimizer_respects_constraints():
    w = core.max_sharpe(*core.moments(returns()), cap=0.3)
    assert abs(w.sum() - 1) < 1e-6 and w.min() > -1e-9 and w.max() < 0.3 + 1e-9


def test_frontier_returns_increase():
    f = core.frontier(*core.moments(returns()), points=10)
    assert len(f) >= 8 and np.all(np.diff(f[:, 1]) >= -1e-6)


def test_backtest_trains_on_the_past_only():
    seen = {}
    def spy(train):
        seen["rows"], seen["last"] = len(train), train.index[-1]
        return core.equal_weight(train.shape[1])
    core.backtest(returns(100), {"spy": spy}, 0.7)
    assert seen["rows"] == 70 and seen["last"] == 69


def test_missing_assets_are_renormalised():
    d = pd.DataFrame({"a": [1.0, np.nan], "b": [3.0, 5.0]})
    assert list(core.portfolio_series(np.array([0.5, 0.5]), d)) == [2.0, 5.0]


def test_with_without_matches_brute_force():
    rng = np.random.default_rng(1)
    on = (rng.random((300, 4)) < 0.6).astype(float)
    mins, group = rng.uniform(0.5, 4, 300), rng.integers(0, 12, 300)
    val = on * rng.normal(1, 1, (300, 4))
    d = ix.with_without(*ix.group_totals(on, val, mins, group))
    a, b = 1, 3
    both, only = (on[:, a] == 1) & (on[:, b] == 1), (on[:, a] == 1) & (on[:, b] == 0)
    expected = 36 * val[both, a].sum() / mins[both].sum() - 36 * val[only, a].sum() / mins[only].sum()
    assert abs(d[a, b] - expected) < 1e-9 and np.isnan(d[a, a])


def test_bootstrap_interval_is_ordered():
    rng = np.random.default_rng(5)
    on = (rng.random((200, 3)) < 0.6).astype(float)
    wm, wv = ix.group_totals(on, on * rng.normal(1, 1, (200, 3)), rng.uniform(1, 3, 200), rng.integers(0, 10, 200))
    lo, hi = ix.bootstrap_ci(wm, wv, n=50)
    assert np.all(lo[~np.isnan(lo)] <= hi[~np.isnan(hi)])


def test_ridge_recovers_a_planted_effect():
    rng = np.random.default_rng(2)
    X = (rng.random((2000, 3)) < 0.5).astype(float)
    y = 5 * X[:, 0] + rng.normal(0, 1, 2000)
    _, b = ix.ridge_fit(X, y, np.ones(2000), lam=1.0)
    assert abs(b[0] - 5) < 0.5 and abs(b[1]) < 0.3


def test_cross_validation_prefers_the_true_model():
    rng = np.random.default_rng(3)
    X = (rng.random((1500, 3)) < 0.5).astype(float)
    y, g, w = 4 * X[:, 0] + rng.normal(0, 1, 1500), rng.integers(0, 30, 1500), np.ones(1500)
    assert ix.grouped_cv(X, y, w, g, 1.0) < ix.grouped_cv(X, y, w, g, None)


def test_similarity_order_keeps_twins_together():
    rng = np.random.default_rng(4)
    s1, s2 = rng.normal(size=(2, 200))
    d = pd.DataFrame({"a": s1 + .1 * rng.normal(size=200), "c": s2 + .1 * rng.normal(size=200),
                      "b": s1 + .1 * rng.normal(size=200), "d": s2 + .1 * rng.normal(size=200)})
    pos = {p: i for i, p in enumerate(viz.similarity_order(d.corr()))}
    assert abs(pos["a"] - pos["b"]) == 1 and abs(pos["c"] - pos["d"]) == 1


def test_pair_table_renders():
    m = pd.DataFrame(np.arange(9.).reshape(3, 3), index=list("abc"), columns=list("abc"))
    assert "background-color: black" in viz.pair_table(m, list("abc")).to_html()
