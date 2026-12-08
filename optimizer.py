"""
Mean-Variance Optimizer (Markowitz)
-----------------------------------
maximise   Sharpe = (w'mu - rf) / sqrt(w' Sigma w)
subject to sum(w) = 1,  0 <= w_i <= MAX_WEIGHT   (long-only, fully invested)
Solved with scipy SLSQP from several random starts to avoid local optima.
"""
import numpy as np
from scipy.optimize import minimize

import config


def perf(w, mu, cov):
    return float(w @ mu), float(np.sqrt(w @ cov @ w))


def _solve(objective, n, max_w, extra_cons=(), tries=15, seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra_cons]
    bounds = [(0.0, max_w)] * n
    best = None
    starts = [np.full(n, 1 / n)] + [rng.dirichlet(np.ones(n)) for _ in range(tries)]
    for x0 in starts:
        res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons)
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("Optimizer failed to converge")
    return best.x


def max_sharpe(mu, cov, rf=config.RISK_FREE, max_w=config.MAX_WEIGHT):
    mu, cov = np.asarray(mu), np.asarray(cov)
    obj = lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w)
    return _solve(obj, len(mu), max_w)


def min_variance(mu, cov, max_w=config.MAX_WEIGHT):
    cov = np.asarray(cov)
    return _solve(lambda w: w @ cov @ w, len(mu), max_w)


def efficient_frontier(mu, cov, max_w=config.MAX_WEIGHT, n_points=40):
    """Minimum-variance portfolio for a grid of target returns."""
    mu, cov = np.asarray(mu), np.asarray(cov)
    n = len(mu)
    r_lo = perf(min_variance(mu, cov, max_w), mu, cov)[0]
    w_hi = _solve(lambda w: -(w @ mu), n, max_w)
    r_hi = perf(w_hi, mu, cov)[0]
    vols, rets = [], []
    for target in np.linspace(r_lo, r_hi, n_points):
        con = {"type": "eq", "fun": lambda w, t=target: w @ mu - t}
        try:
            w = _solve(lambda w: w @ cov @ w, n, max_w, extra_cons=[con], tries=3)
            r, v = perf(w, mu, cov)
            rets.append(r); vols.append(v)
        except RuntimeError:
            continue
    return np.array(vols), np.array(rets)


def random_portfolios(mu, cov, n=20000, max_w=config.MAX_WEIGHT, seed=config.RANDOM_SEED):
    """Monte-Carlo cloud of feasible portfolios (for the frontier chart)."""
    mu, cov = np.asarray(mu), np.asarray(cov)
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(mu)), size=n * 2)
    W = W[(W <= max_w).all(axis=1)][:n]
    rets = W @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    return vols, rets, (rets - config.RISK_FREE) / vols
