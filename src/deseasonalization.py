"""
Intraday deseasonalization for rotated return modes.

Implements:
- Intraday volatility profile V_k(t_intra) = mean_d |R_k(d*T_day + t_intra)|
- Deseasonalized residuals R_tilde_k(t) = R_k(t) / V_k(t mod T_day)
- Rolling local quantile thresholds
- Local-threshold POT EVT

# Custom — Context7 found no library equivalent for paper's local-threshold EVT
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


def compute_intraday_volatility_profile(
    modes: np.ndarray,
    n_days: int,
    t_day: int,
) -> np.ndarray:
    """
    Compute mean intraday absolute-return profile for each mode.

    V_k(t_intra) = (1/N_days) * sum_{d=0}^{N_days-1} |R_k(d*T_day + t_intra)|

    Parameters
    ----------
    modes : np.ndarray, shape (K, T)
        Whitened mode series. T = n_days * t_day.
    n_days : int
        Number of trading days.
    t_day : int
        Retained seconds per day.

    Returns
    -------
    np.ndarray, shape (K, t_day)
        Intraday volatility profile V_k(t_intra) for each mode k.
    """
    K, T = modes.shape
    assert T == n_days * t_day, f"T={T} != n_days*t_day={n_days*t_day}"

    # Reshape: (K, n_days, t_day)
    modes_3d = modes.reshape(K, n_days, t_day)

    # Mean absolute value over days
    V = np.mean(np.abs(modes_3d), axis=1)  # (K, t_day)

    return V


def deseasonalize(
    modes: np.ndarray,
    V: np.ndarray,
    n_days: int,
    t_day: int,
    min_vol: float = 1e-8,
) -> np.ndarray:
    """
    Compute deseasonalized residual mode series.

    R_tilde_k(t) = R_k(t) / V_k(t mod T_day)

    Parameters
    ----------
    modes : np.ndarray, shape (K, T)
        Whitened mode series.
    V : np.ndarray, shape (K, t_day)
        Intraday volatility profile.
    n_days : int
        Number of trading days.
    t_day : int
        Retained seconds per day.
    min_vol : float
        Minimum volatility to avoid division by zero.

    Returns
    -------
    np.ndarray, shape (K, T)
        Deseasonalized residual modes.
    """
    K, T = modes.shape

    # Broadcast V over all days: shape (K, T)
    V_full = np.tile(V, n_days)  # (K, T)
    V_full = np.maximum(V_full, min_vol)

    return modes / V_full


def compute_rolling_local_threshold(
    X: np.ndarray,
    alpha: float,
    W: int,
    strictly_trailing: bool = True,
) -> np.ndarray:
    """
    Compute rolling local quantile threshold for a time series.

    u(t) = empirical (1-alpha)-quantile of X[t-W : t] (strictly trailing).

    Warm-up period: first W observations have threshold = NaN.

    Parameters
    ----------
    X : np.ndarray, shape (T,)
        Input time series.
    alpha : float
        Tail probability.
    W : int
        Rolling window length in samples.
    strictly_trailing : bool
        If True, use X[t-W:t] (does not include t itself).

    Returns
    -------
    np.ndarray, shape (T,)
        Local threshold array; NaN for t < W.
    """
    T = len(X)
    thresholds = np.full(T, np.nan)
    q_level = 1.0 - alpha

    # Use pandas rolling for efficiency
    s = pd.Series(X)
    rolling_q = s.rolling(window=W, min_periods=W).quantile(q_level)
    if strictly_trailing:
        # shift so that at time t we use [t-W, t-1]
        rolling_q = rolling_q.shift(1)
    thresholds = rolling_q.values

    return thresholds


def local_threshold_pot_analysis(
    X: np.ndarray,
    alpha: float,
    W: int,
    gpd_fit_fn,  # callable: fit_gpd(exceedances) -> (gamma, sigma, se_g, se_s)
    nrmsd_fn,    # callable: compute_nrmsd(exc, gamma, sigma) -> float
    fs_fn,       # callable: ferro_segers_extremal_index(times) -> float
) -> dict:
    """
    Full local-threshold POT analysis for one series, one alpha, one window.

    Parameters
    ----------
    X : np.ndarray
        Deseasonalized residual mode series.
    alpha : float
        Tail probability.
    W : int
        Rolling window length.
    gpd_fit_fn, nrmsd_fn, fs_fn : callable
        Functions from gpd_fitting module.

    Returns
    -------
    dict with keys: n_exc, gamma_hat, sigma_hat, se_gamma, se_sigma,
                    theta_hat, rho
    """
    thresholds = compute_rolling_local_threshold(X, alpha, W)

    # Identify exceedances (warm-up excluded)
    valid = ~np.isnan(thresholds)
    exc_mask = valid & (X > thresholds)
    exc_times = np.where(exc_mask)[0]
    exceedances = X[exc_mask] - thresholds[exc_mask]

    n_exc = len(exceedances)
    if n_exc < 10:
        return {
            "n_exc": n_exc,
            "gamma_hat": np.nan, "sigma_hat": np.nan,
            "se_gamma": np.nan, "se_sigma": np.nan,
            "theta_hat": np.nan, "rho": np.nan,
        }

    try:
        gamma_hat, sigma_hat, se_gamma, se_sigma = gpd_fit_fn(exceedances)
    except Exception:
        return {
            "n_exc": n_exc,
            "gamma_hat": np.nan, "sigma_hat": np.nan,
            "se_gamma": np.nan, "se_sigma": np.nan,
            "theta_hat": np.nan, "rho": np.nan,
        }

    rho = nrmsd_fn(exceedances, gamma_hat, sigma_hat)
    theta_hat = fs_fn(exc_times)

    return {
        "n_exc": n_exc,
        "gamma_hat": gamma_hat,
        "sigma_hat": sigma_hat,
        "se_gamma": se_gamma,
        "se_sigma": se_sigma,
        "theta_hat": theta_hat,
        "rho": rho,
    }
