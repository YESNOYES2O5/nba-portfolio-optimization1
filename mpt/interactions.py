"""Layer 1b: generic 'with vs without' analysis. Knows nothing about basketball.
Data is a list of time slices. In each slice some assets are 'on' (present) and each earns a value.
Arrays: on (slices x assets, 1 if present), val (slices x assets, 0 when absent), mins (slices), group (slices)."""
import warnings
import numpy as np


def ridge_fit(X, y, w, lam):
    """Weighted ridge regression: minimise sum w*(y - a - X b)^2 + lam * sum b^2. The intercept a is not penalised."""
    xm, ym = np.average(X, axis=0, weights=w), np.average(y, weights=w)
    Xc = X - xm
    b = np.linalg.solve(Xc.T @ (Xc * w[:, None]) + lam * np.eye(X.shape[1]), Xc.T @ ((y - ym) * w))
    return ym - xm @ b, b


def grouped_cv(X, y, w, group, lam, folds=5, seed=0):
    """Held-out weighted squared error. Whole groups (e.g. games) are held out together. lam=None: constant model."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(group, return_inverse=True)
    fold = rng.integers(0, folds, len(ids))[inv]
    err = 0.0
    for k in range(folds):
        tr, te = fold != k, fold == k
        if lam is None:
            pred = np.average(y[tr], weights=w[tr])
        else:
            a, b = ridge_fit(X[tr], y[tr], w[tr], lam)
            pred = a + X[te] @ b
        err += np.sum(w[te] * (y[te] - pred) ** 2)
    return err / w.sum()


def group_totals(on, val, mins, group):
    """Per-group totals. [g, A, B] = A's minutes (or value) in slices where B was also on."""
    ids, inv = np.unique(group, return_inverse=True)
    n = on.shape[1]
    with_min, with_val = np.zeros((len(ids), n, n)), np.zeros((len(ids), n, n))
    for g in range(len(ids)):
        s = inv == g
        with_min[g] = (on[s] * mins[s, None]).T @ on[s]
        with_val[g] = val[s].T @ on[s]
    return with_min, with_val


def with_without(with_min, with_val, pick=None, per=36):
    """[A, B] = A's value per `per` minutes with B on minus without B. `pick` chooses groups (used by the bootstrap)."""
    if pick is not None:
        with_min, with_val = with_min[pick], with_val[pick]
    wm, wv = with_min.sum(0), with_val.sum(0)
    tm, tv = np.diag(wm)[:, None], np.diag(wv)[:, None]       # the diagonal holds each asset's own totals
    with np.errstate(divide="ignore", invalid="ignore"):
        d = per * wv / wm - per * (tv - wv) / (tm - wm)
    np.fill_diagonal(d, np.nan)
    return d


def bootstrap_ci(with_min, with_val, n=1000, seed=0, level=95):
    """Resample whole groups with replacement; return (lower, upper) interval for every [A, B] cell."""
    rng, g = np.random.default_rng(seed), len(with_min)
    boots = np.array([with_without(with_min, with_val, rng.integers(0, g, g)) for _ in range(n)])
    tail = (100 - level) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                       # the diagonal is all-NaN by design
        return np.nanpercentile(boots, [tail, 100 - tail], axis=0)
