"""Run with:  pytest -q   -  quick sanity tests for the maths."""
import numpy as np
import pandas as pd

from src import metrics, optimizer


def test_max_drawdown_simple():
    r = pd.Series([0.10, -0.20, 0.05])          # 1.1 -> 0.88 : drawdown = -20%
    assert abs(metrics.max_drawdown(r) - (-0.20)) < 1e-9


def test_var_cvar_order():
    r = pd.Series(np.random.default_rng(0).normal(0, .01, 2000))
    var, cvar = metrics.var_cvar(r)
    assert cvar <= var < 0                       # CVaR is always a worse loss than VaR


def test_beta_of_benchmark_is_one():
    b = pd.Series(np.random.default_rng(1).normal(0, .01, 500))
    assert abs(metrics.beta(b, b) - 1) < 1e-12


def test_optimizer_constraints():
    mu = np.array([.12, .10, .15, .08, .11])
    A = np.random.default_rng(2).normal(size=(5, 5))
    cov = A @ A.T / 50 + np.eye(5) * 0.02
    w = optimizer.max_sharpe(mu, cov, max_w=0.4)
    assert abs(w.sum() - 1) < 1e-6 and (w >= -1e-9).all() and (w <= 0.4 + 1e-6).all()


def test_optimizer_beats_equal_weight_in_sample():
    mu = np.array([.12, .10, .15, .08, .11])
    A = np.random.default_rng(3).normal(size=(5, 5))
    cov = A @ A.T / 50 + np.eye(5) * 0.02
    w = optimizer.max_sharpe(mu, cov, max_w=0.4)
    sr = lambda x: (x @ mu) / np.sqrt(x @ cov @ x)
    assert sr(w) >= sr(np.full(5, .2)) - 1e-9
