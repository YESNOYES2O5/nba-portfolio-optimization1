"""Layer 1: generic Modern Portfolio Theory. Knows nothing about basketball.
Input: a table of 'returns' (rows = time periods, columns = assets), oldest row first."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def moments(returns: pd.DataFrame):
    """Expected return per asset (mean) and the covariance matrix."""
    return returns.mean().values, returns.cov().values


def stats(w, mu, cov):
    """Portfolio expected return, risk (std dev), and return/risk ratio."""
    ret, risk = w @ mu, np.sqrt(w @ cov @ w)
    return ret, risk, ret / risk


def _solve(objective, n, cap, extra=()):
    """Shared optimizer: weights sum to 1, each between 0 and cap."""
    res = minimize(objective, np.full(n, 1 / n), method="SLSQP",
                   bounds=[(0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra])
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def max_sharpe(mu, cov, cap=0.25):
    return _solve(lambda w: -(w @ mu) / np.sqrt(w @ cov @ w), len(mu), cap)


def min_variance(cov, cap=0.25):
    return _solve(lambda w: w @ cov @ w, len(cov), cap)


def equal_weight(n):
    return np.full(n, 1 / n)


def top_n(mu, k=5):
    """Equal weight on the k assets with the highest mean; ignores risk."""
    w = np.zeros(len(mu))
    w[np.argsort(mu)[-k:]] = 1 / k
    return w


def frontier(mu, cov, cap=0.25, points=40):
    """For each target return, the lowest-risk portfolio. Returns (risk, return) pairs."""
    n = len(mu)
    lo = stats(min_variance(cov, cap), mu, cov)[0]
    hi = stats(_solve(lambda w: -(w @ mu), n, cap), mu, cov)[0]
    out = []
    for t in np.linspace(lo, hi, points):
        hit = {"type": "eq", "fun": lambda w, t=t: w @ mu - t}  # t=t pins this loop's target
        try:
            w = _solve(lambda w: w @ cov @ w, n, cap, [hit])
            out.append(stats(w, mu, cov)[:2][::-1])
        except RuntimeError:
            pass
    return np.array(out)


def portfolio_series(w, data: pd.DataFrame):
    """Portfolio return each period. Missing assets (NaN) are dropped and weights renormalised."""
    present = data.notna().values
    return pd.Series((np.nan_to_num(data.values) * w).sum(1) / (present * w).sum(1), index=data.index)


def backtest(returns: pd.DataFrame, strategies: dict, train_frac=0.7):
    """strategies = {name: function(train_table) -> weights}. Fit on early rows, score on later rows."""
    k = int(len(returns) * train_frac)
    train, test = returns.iloc[:k], returns.iloc[k:]
    rows = {}
    for name, pick in strategies.items():
        s = portfolio_series(pick(train), test)
        rows[name] = {"mean": s.mean(), "std": s.std(), "sharpe": s.mean() / s.std()}
    return pd.DataFrame(rows).T.round(3)
