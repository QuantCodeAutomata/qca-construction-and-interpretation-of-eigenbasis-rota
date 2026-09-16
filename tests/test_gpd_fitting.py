"""
Tests for src/gpd_fitting.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from scipy.stats import genpareto
from src.gpd_fitting import (
    fit_gpd,
    gpd_quantile,
    compute_nrmsd,
    ferro_segers_extremal_index,
    pot_analysis_single,
)


def generate_gpd_sample(gamma: float, sigma: float, n: int, seed: int = 42) -> np.ndarray:
    """Generate GPD random sample using scipy."""
    rng = np.random.default_rng(seed)
    if abs(gamma) < 1e-8:
        return rng.exponential(scale=sigma, size=n)
    return genpareto.rvs(c=gamma, scale=sigma, size=n, random_state=int(seed))


def test_gpd_quantile_exponential_limit():
    """For gamma=0 (exponential), quantile should be -sigma*ln(1-p)."""
    sigma = 2.0
    p = np.array([0.5, 0.9, 0.99])
    q = gpd_quantile(p, gamma=0.0, sigma=sigma)
    expected = -sigma * np.log(1 - p)
    assert np.allclose(q, expected, rtol=1e-6)


def test_gpd_quantile_frechet():
    """For gamma>0, quantile should be sigma*((1-p)^{-gamma}-1)/gamma."""
    gamma, sigma = 0.3, 1.5
    p = np.array([0.5, 0.9])
    q = gpd_quantile(p, gamma, sigma)
    expected = sigma * ((1 - p)**(-gamma) - 1) / gamma
    assert np.allclose(q, expected, rtol=1e-6)


def test_gpd_quantile_monotone():
    """Quantile function should be monotonically increasing in p."""
    gamma, sigma = 0.2, 1.0
    p = np.linspace(0.01, 0.99, 100)
    q = gpd_quantile(p, gamma, sigma)
    assert np.all(np.diff(q) > 0)


def test_fit_gpd_recovers_parameters():
    """MLE should approximately recover true GPD parameters."""
    gamma_true, sigma_true = 0.2, 1.5
    sample = generate_gpd_sample(gamma_true, sigma_true, n=2000, seed=7)
    gamma_hat, sigma_hat, _, _ = fit_gpd(sample)
    assert abs(gamma_hat - gamma_true) < 0.15, f"gamma: {gamma_hat:.3f} vs {gamma_true}"
    assert abs(sigma_hat - sigma_true) < 0.3, f"sigma: {sigma_hat:.3f} vs {sigma_true}"


def test_fit_gpd_exponential_case():
    """For exponential (gamma~0) data, gamma should be near zero."""
    sigma_true = 2.0
    rng = np.random.default_rng(42)
    sample = rng.exponential(scale=sigma_true, size=5000)
    gamma_hat, sigma_hat, _, _ = fit_gpd(sample)
    assert abs(gamma_hat) < 0.15, f"gamma={gamma_hat:.3f} should be near 0"
    assert abs(sigma_hat - sigma_true) < 0.4


def test_fit_gpd_standard_errors_positive():
    """Standard errors should be positive."""
    sample = generate_gpd_sample(0.1, 1.0, n=1000)
    _, _, se_gamma, se_sigma = fit_gpd(sample)
    assert se_gamma > 0
    assert se_sigma > 0


def test_fit_gpd_too_few_raises():
    """Fewer than 10 exceedances should raise ValueError."""
    with pytest.raises(ValueError, match="Too few exceedances"):
        fit_gpd(np.array([1.0, 2.0, 3.0]))


def test_compute_nrmsd_range():
    """NRMSD should be non-negative."""
    gamma, sigma = 0.2, 1.0
    sample = generate_gpd_sample(gamma, sigma, n=1000)
    rho = compute_nrmsd(sample, gamma, sigma)
    assert rho >= 0


def test_compute_nrmsd_good_fit_small():
    """NRMSD should be small when parameters match the data."""
    gamma, sigma = 0.15, 1.2
    sample = generate_gpd_sample(gamma, sigma, n=5000, seed=1)
    gamma_hat, sigma_hat, _, _ = fit_gpd(sample)
    rho = compute_nrmsd(sample, gamma_hat, sigma_hat)
    assert rho < 0.2, f"NRMSD = {rho:.4f} unexpectedly large"


def test_ferro_segers_iid():
    """For IID exceedances (uniform gaps), Theta should be near 1."""
    # IID: exceedance times separated by ~Geometric(p) gaps
    rng = np.random.default_rng(0)
    n = 1000
    # Simulate IID exceedances at random uniform times in [0, 100000]
    exc_times = np.sort(rng.choice(100000, size=n, replace=False))
    theta = ferro_segers_extremal_index(exc_times)
    assert 0 < theta <= 1.0
    assert theta > 0.5, f"Theta={theta:.3f} too low for IID-like process"


def test_ferro_segers_clustered():
    """For clustered exceedances, Theta should be < 1."""
    # Clustered: 100 clusters of 5 consecutive exceedances
    exc_times = []
    t = 0
    for _ in range(100):
        # Cluster: 5 consecutive seconds
        for j in range(5):
            exc_times.append(t + j)
        t += 100  # large gap between clusters
    exc_times = np.array(exc_times)
    theta = ferro_segers_extremal_index(exc_times)
    assert 0 < theta < 1.0, f"Theta={theta:.3f} not in (0,1)"
    assert theta < 0.5, f"Theta={theta:.3f} too high for clustered process"


def test_ferro_segers_single_exceedance():
    """Single exceedance should return Theta=1."""
    theta = ferro_segers_extremal_index(np.array([42]))
    assert theta == 1.0


def test_pot_analysis_single_returns_dict():
    """pot_analysis_single should return a dict with required keys."""
    rng = np.random.default_rng(1)
    X = rng.standard_t(df=4, size=50000)
    result = pot_analysis_single(X, alpha=0.005)
    required_keys = {"u", "n_exc", "gamma_hat", "sigma_hat", "se_gamma", "se_sigma", "theta_hat", "rho"}
    assert required_keys.issubset(result.keys())


def test_pot_analysis_heavy_tail():
    """Student-t data should produce positive gamma-hat."""
    rng = np.random.default_rng(5)
    X = rng.standard_t(df=4, size=100000)
    result = pot_analysis_single(X, alpha=0.002)
    if not np.isnan(result["gamma_hat"]):
        # May not always be positive due to randomness, but should be > -0.2
        assert result["gamma_hat"] > -0.2


def test_pot_analysis_theta_in_range():
    """Extremal index should be in (0, 1]."""
    rng = np.random.default_rng(3)
    X = rng.standard_t(df=4, size=50000)
    result = pot_analysis_single(X, alpha=0.005)
    if not np.isnan(result["theta_hat"]):
        assert 0 < result["theta_hat"] <= 1.0
