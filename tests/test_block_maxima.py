"""
Tests for src/block_maxima.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from src.block_maxima import (
    pot_tail_survival,
    pot_implied_daily_maxima_cdf,
    pot_implied_daily_maxima_pdf,
    extract_daily_maxima,
)


def test_pot_tail_survival_at_threshold():
    """Survival at x=u should equal p_u."""
    gamma, sigma, u, p_u = 0.2, 1.0, 3.0, 0.01
    surv = pot_tail_survival(np.array([u]), gamma, sigma, u, p_u)
    assert np.isclose(surv[0], p_u, rtol=1e-6)


def test_pot_tail_survival_decreasing():
    """Survival function should be monotonically decreasing in x."""
    gamma, sigma, u, p_u = 0.1, 2.0, 2.0, 0.05
    x = np.linspace(u, u + 10, 100)
    surv = pot_tail_survival(x, gamma, sigma, u, p_u)
    assert np.all(np.diff(surv) <= 0)


def test_pot_tail_survival_exponential():
    """For gamma=0, survival should be exponential."""
    sigma, u, p_u = 1.5, 2.0, 0.02
    x = np.array([2.0, 3.0, 4.0])
    surv = pot_tail_survival(x, gamma=0.0, sigma=sigma, u=u, p_u=p_u)
    expected = p_u * np.exp(-(x - u) / sigma)
    assert np.allclose(surv, expected, rtol=1e-6)


def test_daily_maxima_cdf_between_0_and_1():
    """CDF should be in [0, 1] everywhere."""
    gamma, sigma, u, p_u, m = 0.2, 1.0, 3.0, 0.01, 21899
    x_grid = np.linspace(0.0, 30.0, 100)
    cdf = pot_implied_daily_maxima_cdf(x_grid, gamma, sigma, u, p_u, m)
    assert np.all(cdf >= 0)
    assert np.all(cdf <= 1)


def test_daily_maxima_cdf_monotone():
    """Daily maxima CDF should be non-decreasing."""
    gamma, sigma, u, p_u, m = 0.1, 1.5, 2.5, 0.02, 21899
    x_grid = np.linspace(2.5, 20.0, 200)
    cdf = pot_implied_daily_maxima_cdf(x_grid, gamma, sigma, u, p_u, m)
    assert np.all(np.diff(cdf) >= -1e-10)


def test_daily_maxima_pdf_non_negative():
    """PDF values should be non-negative."""
    gamma, sigma, u, p_u, m = 0.2, 1.0, 3.0, 0.005, 21899
    x_grid = np.linspace(3.0, 30.0, 300)
    pdf = pot_implied_daily_maxima_pdf(x_grid, gamma, sigma, u, p_u, m)
    assert np.all(pdf >= 0)


def test_extract_daily_maxima_shape():
    """Daily maxima should have shape (K, n_days)."""
    K, n_days, t_day = 5, 20, 100
    rng = np.random.default_rng(0)
    modes = rng.normal(0, 1, (K, n_days * t_day))
    maxima = extract_daily_maxima(modes, n_days, t_day)
    assert maxima.shape == (K, n_days)


def test_extract_daily_maxima_values():
    """Daily maxima should be the actual maximum within each block."""
    K, n_days, t_day = 2, 3, 10
    rng = np.random.default_rng(1)
    modes = rng.normal(0, 1, (K, n_days * t_day))
    maxima = extract_daily_maxima(modes, n_days, t_day)
    for d in range(n_days):
        for k in range(K):
            block = modes[k, d * t_day : (d+1) * t_day]
            assert maxima[k, d] == block.max()


def test_extract_daily_maxima_greater_than_min():
    """Each daily maximum should be >= the minimum value in that block."""
    K, n_days, t_day = 3, 5, 50
    rng = np.random.default_rng(2)
    modes = rng.standard_t(df=4, size=(K, n_days * t_day))
    maxima = extract_daily_maxima(modes, n_days, t_day)
    for d in range(n_days):
        for k in range(K):
            block = modes[k, d * t_day : (d+1) * t_day]
            assert maxima[k, d] >= block.min()
