"""
Experiment 3: POT-implied extreme-value distribution for daily block maxima.

For each of the first 5 modes at threshold u=15:
- Estimate GPD parameters
- Convert to daily-maxima CDF/PDF via F(x)^m approximation
- Compare with empirical daily block maxima
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from data.simulate_taq import synthetic_mode_series
from src.gpd_fitting import fit_gpd, compute_nrmsd
from src.block_maxima import (
    pot_implied_daily_maxima_cdf,
    pot_implied_daily_maxima_pdf,
    extract_daily_maxima,
    pot_tail_survival,
)
from src.data_processing import T_DAY, N_DAYS

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_MODES = 5
FIXED_THRESHOLD = 4.0  # Paper uses u=15; with synthetic data, we use u corresponding to ~99.9th pctl


def run_exp3(
    modes: np.ndarray = None,
    n_days: int = N_DAYS,
    t_day: int = T_DAY,
    u_override: float = None,
    save_results: bool = True,
    seed: int = 42,
) -> dict:
    """
    Run Experiment 3: POT-implied daily block maxima.

    Parameters
    ----------
    modes : np.ndarray, shape (5, T), optional
        Mode series. If None, generates synthetic data.
    n_days : int
        Number of trading days.
    t_day : int
        Retained seconds per day (block size m).
    u_override : float, optional
        Fixed threshold u. Paper uses 15; for synthetic data, auto-set to 99.9th pctl.
    save_results : bool
        Whether to save figures.
    seed : int
        Random seed.

    Returns
    -------
    dict
        GPD parameters, implied CDF, and daily maxima per mode.
    """
    print(f"\n{'='*60}")
    print("Experiment 3: POT-Implied Daily Block Maxima")
    print(f"{'='*60}")

    if modes is None:
        print("Generating synthetic mode series...")
        modes = synthetic_mode_series(n_modes=N_MODES, n_days=n_days, t_day=t_day, seed=seed)
    print(f"Mode series shape: {modes.shape}")

    T_total = n_days * t_day
    m = t_day  # block size = 1 trading day in seconds

    mode_results = {}
    for k in range(N_MODES):
        Xk = modes[k]

        # Threshold
        if u_override is not None:
            u = u_override
        else:
            # Auto-set to ~99.9th percentile to match paper's intent
            u = np.quantile(Xk, 0.999)

        exceedances = Xk[Xk > u] - u
        n_exc = len(exceedances)
        p_u = n_exc / T_total

        print(f"\nMode {k+1}: u={u:.4f}, n_exc={n_exc}, p_u={p_u:.6f}")

        if n_exc < 10:
            print(f"  Insufficient exceedances; skipping mode {k+1}")
            mode_results[k+1] = {"n_exc": n_exc, "u": u}
            continue

        # Fit GPD
        gamma_hat, sigma_hat, se_gamma, se_sigma = fit_gpd(exceedances)
        print(f"  GPD fit: gamma={gamma_hat:.4f} (se={se_gamma:.4f}), "
              f"sigma={sigma_hat:.4f} (se={se_sigma:.4f})")

        # Extract empirical daily maxima
        daily_maxima_all = extract_daily_maxima(modes, n_days, t_day)  # (N_MODES, n_days)
        daily_max_k = daily_maxima_all[k]  # shape (n_days,)
        print(f"  Empirical daily maxima: mean={daily_max_k.mean():.4f}, "
              f"max={daily_max_k.max():.4f}, min={daily_max_k.min():.4f}")

        # Evaluate POT-implied CDF on grid
        x_min = max(u * 0.5, daily_max_k.min() * 0.5)
        x_max = daily_max_k.max() * 1.5
        x_grid = np.linspace(x_min, x_max, 500)

        G_day_cdf = pot_implied_daily_maxima_cdf(x_grid, gamma_hat, sigma_hat, u, p_u, m)
        G_day_pdf = pot_implied_daily_maxima_pdf(x_grid, gamma_hat, sigma_hat, u, p_u, m)

        mode_results[k+1] = {
            "u": u,
            "n_exc": n_exc,
            "p_u": p_u,
            "gamma_hat": gamma_hat,
            "sigma_hat": sigma_hat,
            "se_gamma": se_gamma,
            "se_sigma": se_sigma,
            "daily_maxima": daily_max_k,
            "x_grid": x_grid,
            "cdf_theoretical": G_day_cdf,
            "pdf_theoretical": G_day_pdf,
        }

    if save_results:
        _plot_exp3_results(mode_results)

    return mode_results


def _plot_exp3_results(mode_results: dict):
    """Plot POT-implied vs empirical daily maxima distributions."""
    n_valid = sum(1 for v in mode_results.values() if "cdf_theoretical" in v)
    if n_valid == 0:
        print("  No valid modes to plot.")
        return

    fig, axes = plt.subplots(2, N_MODES, figsize=(5 * N_MODES, 10))
    fig.suptitle("Experiment 3: POT-Implied vs Empirical Daily Maxima", fontsize=13)

    for k in range(1, N_MODES + 1):
        res = mode_results.get(k, {})
        if "cdf_theoretical" not in res:
            continue

        daily_max = res["daily_maxima"]
        x_grid = res["x_grid"]
        cdf_th = res["cdf_theoretical"]
        pdf_th = res["pdf_theoretical"]

        # CDF comparison
        ax_cdf = axes[0, k - 1]
        # Empirical CDF
        sorted_max = np.sort(daily_max)
        n_d = len(sorted_max)
        emp_cdf = np.arange(1, n_d + 1) / n_d
        ax_cdf.step(sorted_max, emp_cdf, where='post', color='steelblue', label='Empirical', linewidth=1.5)
        ax_cdf.plot(x_grid, cdf_th, 'r-', label='POT-implied', linewidth=1.5)
        ax_cdf.set_title(f"Mode {k}: CDF")
        ax_cdf.set_xlabel("Daily max R_k")
        ax_cdf.set_ylabel("CDF")
        ax_cdf.legend(fontsize=7)
        ax_cdf.axvline(x=res["u"], color='gray', linestyle=':', alpha=0.7, label=f'u={res["u"]:.2f}')

        # PDF/density comparison
        ax_pdf = axes[1, k - 1]
        # KDE of empirical
        from scipy.stats import gaussian_kde
        if len(daily_max) > 3:
            kde = gaussian_kde(daily_max, bw_method='silverman')
            x_kde = np.linspace(daily_max.min() * 0.8, daily_max.max() * 1.2, 200)
            ax_pdf.plot(x_kde, kde(x_kde), 'b-', label='Empirical KDE', linewidth=1.5)
        ax_pdf.plot(x_grid, pdf_th, 'r-', label='POT-implied PDF', linewidth=1.5)
        ax_pdf.set_title(f"Mode {k}: PDF")
        ax_pdf.set_xlabel("Daily max R_k")
        ax_pdf.set_ylabel("Density")
        ax_pdf.legend(fontsize=7)

    plt.tight_layout()
    outfile = RESULTS_DIR / "exp3_block_maxima.png"
    plt.savefig(outfile, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outfile}")


if __name__ == "__main__":
    results = run_exp3(save_results=True)
    print("\nExperiment 3 completed.")
    for k, v in results.items():
        if "gamma_hat" in v:
            print(f"  Mode {k}: gamma={v['gamma_hat']:.4f}, sigma={v['sigma_hat']:.4f}")
