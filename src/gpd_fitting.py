"""
Custom Generalized Pareto Distribution (GPD) MLE fitting.

Implements paper-exact GPD fitting with:
- Custom MLE via scipy.optimize.minimize (avoids scipy.stats.genpareto limitations)
- NRMSD goodness-of-fit statistic (paper-specific)
- Ferro-Segers extremal index estimator
- Asymptotic standard errors per paper formulas

# Custom — Context7 found no library equivalent for paper's NRMSD and Ferro-Segers
"""
import numpy as np
from scipy import optimize, stats
from typing import Optional, Tuple


def gpd_log_likelihood(
    params: np.ndarray, exceedances: np.ndarray
) -> float:
    """
    Negative log-likelihood of GPD for exceedances.

    l(gamma, log_sigma) = -n ln(sigma) - (1 + 1/gamma) sum_i ln(1 + gamma x_i / sigma)

    Uses log(sigma) parameterization to enforce sigma > 0.
    Supports the exponential limit as gamma -> 0.

    Parameters
    ----------
    params : np.ndarray, shape (2,)
        [gamma, log_sigma]
    exceedances : np.ndarray, shape (n,)
        Exceedance values x_i = X_{t_i} - u > 0.

    Returns
    -------
    float
        Negative log-likelihood (to be minimized).
    """
    gamma, log_sigma = params
    sigma = np.exp(log_sigma)
    n = len(exceedances)

    if abs(gamma) < 1e-8:  # exponential limit
        # GPD -> Exponential(1/sigma)
        return n * log_sigma + np.sum(exceedances) / sigma

    z = 1.0 + gamma * exceedances / sigma
    if np.any(z <= 0):
        return 1e15  # constraint violated

    log_z = np.log(z)
    nll = n * log_sigma + (1.0 + 1.0 / gamma) * np.sum(log_z)
    return nll


def fit_gpd(
    exceedances: np.ndarray,
    gamma_init: float = 0.1,
    sigma_init: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """
    Fit GPD by MLE to exceedances.

    Parameters
    ----------
    exceedances : np.ndarray
        Positive exceedance values x_i = X - u > 0.
    gamma_init : float
        Initial shape parameter.
    sigma_init : float, optional
        Initial scale. Defaults to mean of exceedances.

    Returns
    -------
    gamma_hat : float
        Estimated shape parameter.
    sigma_hat : float
        Estimated scale parameter.
    se_gamma : float
        Asymptotic standard error of gamma.
    se_sigma : float
        Asymptotic standard error of sigma.
    """
    if len(exceedances) < 10:
        raise ValueError(f"Too few exceedances ({len(exceedances)}) for GPD fitting")

    n = len(exceedances)
    if sigma_init is None:
        sigma_init = np.mean(exceedances)

    x0 = np.array([gamma_init, np.log(sigma_init)])

    result = optimize.minimize(
        gpd_log_likelihood,
        x0,
        args=(exceedances,),
        method="Nelder-Mead",
        options={"maxiter": 10000, "xatol": 1e-8, "fatol": 1e-8},
    )

    # Also try L-BFGS-B for comparison
    result2 = optimize.minimize(
        gpd_log_likelihood,
        x0,
        args=(exceedances,),
        method="L-BFGS-B",
        options={"maxiter": 10000},
    )

    # Take whichever converged with lower NLL
    if result2.success and result2.fun < result.fun:
        result = result2

    gamma_hat = result.x[0]
    sigma_hat = np.exp(result.x[1])

    # Asymptotic standard errors (paper Eq.)
    # var(gamma-hat) ~ (1/n)(1+gamma)^2
    # var(sigma-hat) ~ (1/n) 2 sigma^2 (1+gamma)
    se_gamma = np.sqrt((1.0 / n) * (1.0 + gamma_hat) ** 2)
    se_sigma = np.sqrt((1.0 / n) * 2.0 * sigma_hat**2 * (1.0 + gamma_hat))

    return gamma_hat, sigma_hat, se_gamma, se_sigma


def gpd_quantile(
    p: np.ndarray,
    gamma: float,
    sigma: float,
) -> np.ndarray:
    """
    GPD quantile function (inverse CDF) G^{-1}(p; gamma, sigma).

    For gamma != 0: G^{-1}(p) = sigma * ((1-p)^{-gamma} - 1) / gamma
    For gamma = 0:  G^{-1}(p) = -sigma * ln(1-p)  (exponential)

    Parameters
    ----------
    p : np.ndarray
        Probabilities in (0, 1).
    gamma : float
        Shape parameter.
    sigma : float
        Scale parameter.

    Returns
    -------
    np.ndarray
        Quantile values.
    """
    if abs(gamma) < 1e-8:
        return -sigma * np.log(1.0 - p)
    return sigma * ((1.0 - p) ** (-gamma) - 1.0) / gamma


def compute_nrmsd(
    exceedances: np.ndarray,
    gamma_hat: float,
    sigma_hat: float,
    plotting_position: str = "hazen",
) -> float:
    """
    Compute the NRMSD goodness-of-fit statistic.

    rho = [1 / (max_x - min_x)] * sqrt[(1/n) * sum_i (G^{-1}(F_emp(x_i)) - x_i)^2]

    where F_emp is the empirical CDF of exceedances and G^{-1} is the
    fitted GPD quantile function.

    Parameters
    ----------
    exceedances : np.ndarray
        Sorted or unsorted exceedances.
    gamma_hat : float
        Fitted shape parameter.
    sigma_hat : float
        Fitted scale parameter.
    plotting_position : str
        Empirical CDF plotting position: 'hazen' (i-0.5)/n or 'weibull' i/(n+1).

    Returns
    -------
    float
        NRMSD statistic rho >= 0 (lower is better fit).
    """
    x_sorted = np.sort(exceedances)
    n = len(x_sorted)

    # Empirical CDF plotting positions
    i = np.arange(1, n + 1, dtype=float)
    if plotting_position == "hazen":
        p_emp = (i - 0.5) / n
    elif plotting_position == "weibull":
        p_emp = i / (n + 1)
    else:
        raise ValueError(f"Unknown plotting_position: {plotting_position}")

    # Theoretical quantiles
    q_theoretical = gpd_quantile(p_emp, gamma_hat, sigma_hat)

    # Residuals
    residuals = q_theoretical - x_sorted
    rmsd = np.sqrt(np.mean(residuals**2))

    x_range = x_sorted[-1] - x_sorted[0]
    if x_range <= 0:
        return np.inf

    return rmsd / x_range


def ferro_segers_extremal_index(
    exceedance_times: np.ndarray,
) -> float:
    """
    Estimate extremal index Theta using Ferro & Segers (2003) estimator.

    Inter-exceedance times: tau_i = t_{i+1} - t_i for i = 1,...,n-1
    where t_i are consecutive exceedance timestamps.

    If max(tau) > 2:
        Theta = min(2 * <tau-1>^2 / <(tau-1)(tau-2)>, 1)
    Else:
        Theta = min(2 * <tau>^2 / <tau^2>, 1)

    Parameters
    ----------
    exceedance_times : np.ndarray
        Sorted integer timestamps (indices) of exceedance events.

    Returns
    -------
    float
        Extremal index estimate Theta in (0, 1].
    """
    if len(exceedance_times) < 2:
        return 1.0

    tau = np.diff(exceedance_times).astype(float)

    if len(tau) == 0:
        return 1.0

    if tau.max() > 2:
        # Ferro-Segers estimator (case max > 2)
        tau1 = tau - 1.0
        tau2 = tau - 2.0
        num = 2.0 * np.mean(tau1) ** 2
        denom = np.mean(tau1 * tau2)
        if denom <= 0:
            theta = 1.0
        else:
            theta = min(num / denom, 1.0)
    else:
        # Ferro-Segers estimator (case max <= 2)
        num = 2.0 * np.mean(tau) ** 2
        denom = np.mean(tau**2)
        if denom <= 0:
            theta = 1.0
        else:
            theta = min(num / denom, 1.0)

    return float(theta)


def pot_analysis_single(
    X: np.ndarray,
    alpha: float,
) -> dict:
    """
    Full POT analysis for a single time series at a given tail probability alpha.

    Parameters
    ----------
    X : np.ndarray, shape (T,)
        Time series (use X or -X for positive / negative tail).
    alpha : float
        Tail probability: threshold u = empirical (1-alpha)-quantile.

    Returns
    -------
    dict with keys: u, n_exc, gamma_hat, sigma_hat, se_gamma, se_sigma,
                    theta_hat, rho
    """
    u = np.quantile(X, 1.0 - alpha)
    exc_mask = X > u
    exc_times = np.where(exc_mask)[0]
    exceedances = X[exc_mask] - u

    n_exc = len(exceedances)
    if n_exc < 10:
        return {
            "u": u, "n_exc": n_exc,
            "gamma_hat": np.nan, "sigma_hat": np.nan,
            "se_gamma": np.nan, "se_sigma": np.nan,
            "theta_hat": np.nan, "rho": np.nan,
        }

    try:
        gamma_hat, sigma_hat, se_gamma, se_sigma = fit_gpd(exceedances)
    except Exception:
        return {
            "u": u, "n_exc": n_exc,
            "gamma_hat": np.nan, "sigma_hat": np.nan,
            "se_gamma": np.nan, "se_sigma": np.nan,
            "theta_hat": np.nan, "rho": np.nan,
        }

    rho = compute_nrmsd(exceedances, gamma_hat, sigma_hat)
    theta_hat = ferro_segers_extremal_index(exc_times)

    return {
        "u": u,
        "n_exc": n_exc,
        "gamma_hat": gamma_hat,
        "sigma_hat": sigma_hat,
        "se_gamma": se_gamma,
        "se_sigma": se_sigma,
        "theta_hat": theta_hat,
        "rho": rho,
    }
