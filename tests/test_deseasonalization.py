"""
Tests for src/deseasonalization.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from src.deseasonalization import (
    compute_intraday_volatility_profile,
    deseasonalize,
    compute_rolling_local_threshold,
    local_threshold_pot_analysis,
)
from src.gpd_fitting import fit_gpd, compute_nrmsd, ferro_segers_extremal_index


def make_synthetic_modes(K=3, n_days=20, t_day=500, seed=0):
    """Create simple synthetic mode series."""
    rng = np.random.default_rng(seed)
    modes = rng.standard_t(df=4, size=(K, n_days * t_day))
    return modes


def test_vol_profile_shape():
    """V should have shape (K, t_day)."""
    modes = make_synthetic_modes(K=3, n_days=10, t_day=200)
    V = compute_intraday_volatility_profile(modes, n_days=10, t_day=200)
    assert V.shape == (3, 200)


def test_vol_profile_positive():
    """Intraday volatility profile should be non-negative."""
    modes = make_synthetic_modes(K=4, n_days=15, t_day=300)
    V = compute_intraday_volatility_profile(modes, n_days=15, t_day=300)
    assert np.all(V >= 0)


def test_vol_profile_mean_approx_correct():
    """V_k(t) should equal mean_d |R_k(d*t_day + t)| by construction."""
    K, n_days, t_day = 2, 5, 100
    modes = make_synthetic_modes(K, n_days, t_day)
    V = compute_intraday_volatility_profile(modes, n_days, t_day)
    # Verify for one stock and one intraday second
    k, t_intra = 0, 37
    expected = np.mean([abs(modes[k, d * t_day + t_intra]) for d in range(n_days)])
    assert np.isclose(V[k, t_intra], expected, rtol=1e-10)


def test_deseasonalize_shape():
    """Deseasonalized series should have same shape as modes."""
    K, n_days, t_day = 3, 10, 200
    modes = make_synthetic_modes(K, n_days, t_day)
    V = compute_intraday_volatility_profile(modes, n_days, t_day)
    R_tilde = deseasonalize(modes, V, n_days, t_day)
    assert R_tilde.shape == modes.shape


def test_deseasonalize_no_inf_nan():
    """Deseasonalized series should not contain inf or NaN."""
    K, n_days, t_day = 3, 10, 200
    modes = make_synthetic_modes(K, n_days, t_day)
    V = compute_intraday_volatility_profile(modes, n_days, t_day)
    R_tilde = deseasonalize(modes, V, n_days, t_day)
    assert not np.any(np.isnan(R_tilde))
    assert not np.any(np.isinf(R_tilde))


def test_rolling_local_threshold_shape():
    """Rolling threshold should have same length as input."""
    T = 10000
    X = np.random.randn(T)
    W = 1000
    thresholds = compute_rolling_local_threshold(X, alpha=0.01, W=W)
    assert len(thresholds) == T


def test_rolling_local_threshold_warmup_nan():
    """First W observations should be NaN (warm-up period)."""
    T = 5000
    W = 500
    X = np.random.randn(T)
    thresholds = compute_rolling_local_threshold(X, alpha=0.05, W=W)
    # Due to strictly trailing shift, first W observations should be NaN
    assert np.all(np.isnan(thresholds[:W]))


def test_rolling_local_threshold_valid_values():
    """Non-NaN thresholds should be finite."""
    T = 5000
    W = 200
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, T)
    thresholds = compute_rolling_local_threshold(X, alpha=0.05, W=W)
    valid = thresholds[~np.isnan(thresholds)]
    assert np.all(np.isfinite(valid))


def test_local_threshold_pot_returns_dict():
    """local_threshold_pot_analysis should return a dict."""
    rng = np.random.default_rng(42)
    X = rng.standard_t(df=4, size=50000)
    result = local_threshold_pot_analysis(
        X, alpha=0.01, W=5000,
        gpd_fit_fn=fit_gpd,
        nrmsd_fn=compute_nrmsd,
        fs_fn=ferro_segers_extremal_index,
    )
    assert isinstance(result, dict)
    required = {"n_exc", "gamma_hat", "sigma_hat", "theta_hat", "rho"}
    assert required.issubset(result.keys())


def test_local_threshold_pot_theta_in_range():
    """Extremal index should be in (0, 1]."""
    rng = np.random.default_rng(7)
    X = rng.standard_t(df=3, size=100000)
    result = local_threshold_pot_analysis(
        X, alpha=0.005, W=10000,
        gpd_fit_fn=fit_gpd,
        nrmsd_fn=compute_nrmsd,
        fs_fn=ferro_segers_extremal_index,
    )
    if not np.isnan(result["theta_hat"]):
        assert 0 < result["theta_hat"] <= 1.0
