"""
POT-implied extreme-value distribution for block maxima.

Converts GPD tail estimates to the distribution of daily (block) maxima
using the tail approximation:
  P(M_day <= x) ≈ F(x)^m ≈ exp(-m * (1-F(x)))
where F(x) is approximated via the GPD tail above threshold u.

# Custom — Context7 found no library equivalent for paper's POT-to-maxima mapping
"""
import numpy as np
from scipy import stats
from typing import Tuple


def pot_tail_survival(
    x: np.ndarray,
    gamma: float,
    sigma: float,
    u: float,
    p_u: float,
) -> np.ndarray:
    """
    Estimate survival function P(X > x) for x >= u via GPD approximation.

    P(X > x) ≈ p_u * [1 + gamma*(x-u)/sigma]^{-1/gamma}   for gamma != 0
    P(X > x) ≈ p_u * exp(-(x-u)/sigma)                    for gamma = 0

    Parameters
    ----------
    x : np.ndarray
        Values at which to evaluate survival function (must be >= u).
    gamma : float
        GPD shape parameter.
    sigma : float
        GPD scale parameter.
    u : float
        Exceedance threshold.
    p_u : float
        Empirical exceedance probability P(X > u) = n_exc / T.

    Returns
    -------
    np.ndarray
        Survival function values.
    """
    excess = np.maximum(x - u, 0.0)
    if abs(gamma) < 1e-8:
        surv = p_u * np.exp(-excess / sigma)
    else:
        z = 1.0 + gamma * excess / sigma
        z = np.maximum(z, 1e-10)  # numerical safety
        surv = p_u * z ** (-1.0 / gamma)
    return surv


def pot_implied_daily_maxima_cdf(
    x_grid: np.ndarray,
    gamma: float,
    sigma: float,
    u: float,
    p_u: float,
    m: int,
) -> np.ndarray:
    """
    Compute the POT-implied CDF of daily maxima at grid points x_grid.

    For x >= u:
      F(x) = 1 - P(X > x) = 1 - p_u * [1 + gamma*(x-u)/sigma]^{-1/gamma}
      G_day(x) = F(x)^m

    For x < u: approximated as (1 - p_u)^m (probability that all obs are < u).

    Parameters
    ----------
    x_grid : np.ndarray
        Grid of values to evaluate.
    gamma : float
        GPD shape.
    sigma : float
        GPD scale.
    u : float
        Threshold.
    p_u : float
        Exceedance probability P(X > u).
    m : int
        Block size (daily retained seconds = T_DAY = 21899).

    Returns
    -------
    np.ndarray
        CDF values G_day(x).
    """
    surv = pot_tail_survival(x_grid, gamma, sigma, u, p_u)
    F = 1.0 - surv
    # For x < u: set surv = p_u (conservative upper bound)
    F = np.where(x_grid < u, 1.0 - p_u, F)
    G_day = F ** m
    return G_day


def pot_implied_daily_maxima_pdf(
    x_grid: np.ndarray,
    gamma: float,
    sigma: float,
    u: float,
    p_u: float,
    m: int,
) -> np.ndarray:
    """
    Compute the POT-implied PDF of daily maxima numerically.

    Uses finite differences of the CDF.

    Parameters
    ----------
    x_grid : np.ndarray
        Sorted grid of values.
    gamma : float
        GPD shape.
    sigma : float
        GPD scale.
    u : float
        Threshold.
    p_u : float
        Exceedance probability.
    m : int
        Block size.

    Returns
    -------
    np.ndarray
        PDF values (same length as x_grid, first point may be NaN).
    """
    cdf = pot_implied_daily_maxima_cdf(x_grid, gamma, sigma, u, p_u, m)
    dx = np.gradient(x_grid)
    pdf = np.gradient(cdf, x_grid)
    pdf = np.maximum(pdf, 0.0)
    return pdf


def extract_daily_maxima(
    modes: np.ndarray,
    n_days: int,
    t_day: int,
) -> np.ndarray:
    """
    Extract within-day maxima for each mode.

    Parameters
    ----------
    modes : np.ndarray, shape (K, T)
        Mode series.
    n_days : int
        Number of trading days.
    t_day : int
        Retained seconds per day.

    Returns
    -------
    np.ndarray, shape (K, n_days)
        Daily maxima for each mode.
    """
    K = modes.shape[0]
    modes_3d = modes.reshape(K, n_days, t_day)
    daily_maxima = modes_3d.max(axis=2)  # (K, n_days)
    return daily_maxima
