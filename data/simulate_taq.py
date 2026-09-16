"""
Synthetic TAQ data generator for testing purposes.
Generates data with similar statistical properties to actual 1-second NYSE TAQ data.

NOTE: This module exists ONLY for testing. Actual experiments require
the 2014 NYSE Daily TAQ data.
"""
import numpy as np
import pandas as pd
from typing import Optional, Tuple


# Paper constants
N_STOCKS_FULL = 479
T_DAY = 21899       # retained seconds per trading day
N_DAYS = 248        # retained full trading days
T_TOTAL = T_DAY * N_DAYS  # = 5_430_952

# Market open/close retained window
MARKET_OPEN_STR = "09:40:00"
MARKET_CLOSE_STR = "15:45:00"  # 3:45 PM = 15:45 (last 15 min before 4 PM excluded)

# Early-close dates to exclude entirely
EARLY_CLOSE_DATES = ["2014-07-03", "2014-11-28", "2014-12-24"]


def generate_synthetic_returns(
    n_stocks: int = 10,
    n_days: int = 10,
    t_day: int = T_DAY,
    n_factors: int = 3,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic 1-second log returns with factor structure.

    Creates returns with:
    - A dominant market factor (mode 1 analog)
    - Sector factors (modes 2-3 analogs)
    - Heavy-tailed innovations (Student-t with 4 dof)
    - Intraday volatility seasonality

    Parameters
    ----------
    n_stocks : int
        Number of stocks.
    n_days : int
        Number of trading days.
    t_day : int
        Retained seconds per day.
    n_factors : int
        Number of latent factors.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    returns : np.ndarray, shape (n_stocks, n_days * t_day)
        Synthetic log returns.
    day_index : np.ndarray, shape (n_days * t_day,)
        Day index (0-based) for each observation.
    """
    rng = np.random.default_rng(seed)
    T = n_days * t_day

    # Factor loadings matrix: shape (n_stocks, n_factors)
    loadings = rng.normal(0, 1, (n_stocks, n_factors))
    # Make factor 1 (market) all positive
    loadings[:, 0] = np.abs(loadings[:, 0])
    # Normalize loadings per factor
    loadings /= np.linalg.norm(loadings, axis=0, keepdims=True)

    # Intraday volatility profile (U-shaped): higher at open/close
    t_intra = np.arange(t_day)
    vol_profile = 1.5 - np.cos(2 * np.pi * t_intra / t_day)  # rough U-shape
    vol_profile /= vol_profile.mean()  # normalize mean to 1
    vol_profile_full = np.tile(vol_profile, n_days)  # shape (T,)

    # Generate heavy-tailed factor innovations (t-distribution, df=4)
    factors = rng.standard_t(df=4, size=(n_factors, T))  # shape (n_factors, T)
    factors *= 0.001  # scale down

    # Stock-specific noise
    idio = rng.standard_t(df=4, size=(n_stocks, T)) * 0.0005

    # Compose returns
    returns = loadings @ factors + idio  # (n_stocks, T)

    # Apply intraday volatility (broadcast)
    returns *= vol_profile_full[np.newaxis, :]

    # Day index
    day_index = np.repeat(np.arange(n_days), t_day)

    return returns, day_index


def synthetic_mode_series(
    n_modes: int = 5,
    n_days: int = N_DAYS,
    t_day: int = T_DAY,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate synthetic whitened mode series R_k(t) for k = 1,...,n_modes.

    Each mode is a unit-variance time series with heavy tails.
    Mode 1 has clustered extremes (Theta < 1) and heavy positive tails.

    Parameters
    ----------
    n_modes : int
        Number of modes to generate.
    n_days : int
        Number of trading days.
    t_day : int
        Seconds per day.
    seed : int
        Random seed.

    Returns
    -------
    modes : np.ndarray, shape (n_modes, n_days * t_day)
        Synthetic whitened mode series.
    """
    rng = np.random.default_rng(seed)
    T = n_days * t_day

    modes = np.zeros((n_modes, T))
    for k in range(n_modes):
        # GARCH(1,1)-like volatility clustering
        sigma2 = np.ones(T)
        eps = rng.standard_t(df=3 + k, size=T)
        h = 1.0
        alpha_g = 0.08
        beta_g = 0.90
        for i in range(1, T):
            if i % t_day == 0:
                h = 1.0  # reset at day boundary
            h = max(0.01, alpha_g * (modes[k, i-1]**2) + beta_g * h + (1 - alpha_g - beta_g))
            sigma2[i] = h
        modes[k] = eps * np.sqrt(sigma2)
        # Normalize to zero mean, unit std
        modes[k] = (modes[k] - modes[k].mean()) / modes[k].std()

    return modes
