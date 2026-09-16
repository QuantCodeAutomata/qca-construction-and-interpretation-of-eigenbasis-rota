"""
Experiment 4: Nonstationarity, deseasonalization, and rolling local-threshold EVT.

For the first 5 modes:
1. Compute and plot intraday volatility profiles V_k(t_intra)
2. Deseasonalize: R_tilde_k = R_k / V_k
3. Compare ACF(|R_k|) vs ACF(|R_tilde_k|)
4. Apply rolling local quantile thresholds (W=10000, W=5000)
5. Estimate GPD, NRMSD, and Ferro-Segers Theta for residuals
6. Compare with fixed-threshold results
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
from statsmodels.graphics.tsaplots import plot_acf

from data.simulate_taq import synthetic_mode_series
from src.deseasonalization import (
    compute_intraday_volatility_profile,
    deseasonalize,
    local_threshold_pot_analysis,
)
from src.gpd_fitting import (
    fit_gpd,
    compute_nrmsd,
    ferro_segers_extremal_index,
    pot_analysis_single,
)
from src.data_processing import T_DAY, N_DAYS

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_MODES = 5
WINDOW_SIZES = [10000, 5000]  # W in seconds (paper main: 10000)
ALPHA_GRID_LOCAL = np.array([0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001])


def run_exp4(
    modes: np.ndarray = None,
    n_days: int = N_DAYS,
    t_day: int = T_DAY,
    alpha_grid: np.ndarray = ALPHA_GRID_LOCAL,
    window_sizes: list = WINDOW_SIZES,
    save_results: bool = True,
    seed: int = 42,
) -> dict:
    """
    Run Experiment 4: Deseasonalization and rolling local-threshold EVT.

    Parameters
    ----------
    modes : np.ndarray, shape (5, T), optional
        Mode series. If None, generates synthetic data.
    n_days : int
        Number of trading days.
    t_day : int
        Retained seconds per day.
    alpha_grid : np.ndarray
        Tail probability grid.
    window_sizes : list of int
        Rolling window sizes in seconds.
    save_results : bool
        Whether to save figures.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Deseasonalized series, ACF arrays, and local-threshold EVT results.
    """
    print(f"\n{'='*60}")
    print("Experiment 4: Deseasonalization and Local-Threshold EVT")
    print(f"{'='*60}")

    if modes is None:
        print("Generating synthetic mode series...")
        modes = synthetic_mode_series(n_modes=N_MODES, n_days=n_days, t_day=t_day, seed=seed)
    print(f"Mode series shape: {modes.shape}")

    # Step 1: Intraday volatility profiles
    print("\nStep 1: Computing intraday volatility profiles...")
    V = compute_intraday_volatility_profile(modes, n_days, t_day)  # (K, t_day)
    print(f"  V shape: {V.shape}")
    for k in range(N_MODES):
        print(f"  Mode {k+1}: V_k mean={V[k].mean():.4f}, min={V[k].min():.4f}, max={V[k].max():.4f}")

    # Step 2: Deseasonalize
    print("\nStep 2: Deseasonalizing modes...")
    R_tilde = deseasonalize(modes, V, n_days, t_day)  # (K, T)
    print(f"  R_tilde shape: {R_tilde.shape}")

    # Step 3: ACF comparison
    print("\nStep 3: Computing ACF of |R_k| and |R_tilde_k|...")
    n_lags_acf = min(100, modes.shape[1] // 10)
    acf_results = {}
    for k in range(N_MODES):
        acf_raw = _compute_acf(np.abs(modes[k]), n_lags_acf)
        acf_deseas = _compute_acf(np.abs(R_tilde[k]), n_lags_acf)
        acf_results[k+1] = {"acf_raw": acf_raw, "acf_deseas": acf_deseas}
        print(f"  Mode {k+1}: ACF(|R_k|) lag-1={acf_raw[1]:.4f}, ACF(|R_tilde_k|) lag-1={acf_deseas[1]:.4f}")

    # Step 4: Fixed-threshold Theta on residuals (intermediate check)
    print("\nStep 4: Fixed-threshold extremal index on deseasonalized residuals...")
    fixed_theta_resid = {}
    for k in range(N_MODES):
        # Use alpha=0.001 as representative threshold
        res = pot_analysis_single(R_tilde[k], alpha=0.001)
        fixed_theta_resid[k+1] = res.get("theta_hat", np.nan)
        print(f"  Mode {k+1}: fixed-threshold Theta (alpha=0.001) = {fixed_theta_resid[k+1]:.4f}")

    # Step 5: Local-threshold EVT
    print("\nStep 5: Rolling local-threshold EVT...")
    local_results = {}
    for W in window_sizes:
        print(f"\n  Window W={W} seconds:")
        local_results[W] = {}
        for k in range(N_MODES):
            local_results[W][k+1] = {}
            for alpha in alpha_grid:
                res = local_threshold_pot_analysis(
                    R_tilde[k], alpha, W,
                    gpd_fit_fn=fit_gpd,
                    nrmsd_fn=compute_nrmsd,
                    fs_fn=ferro_segers_extremal_index,
                )
                res.update({"alpha": alpha})
                local_results[W][k+1][alpha] = res

            # Print summary for representative alpha
            alpha_rep = 0.001
            rep = local_results[W][k+1].get(alpha_rep, {})
            print(f"    Mode {k+1}: alpha={alpha_rep}, "
                  f"gamma={rep.get('gamma_hat', np.nan):.4f}, "
                  f"Theta={rep.get('theta_hat', np.nan):.4f}, "
                  f"n_exc={rep.get('n_exc', 0)}")

    # Assemble comparison DataFrame
    comparison_rows = []
    for W in window_sizes:
        for k in range(1, N_MODES + 1):
            for alpha, res in local_results[W][k].items():
                comparison_rows.append({
                    "window": W,
                    "mode": k,
                    "alpha": alpha,
                    "gamma_hat": res.get("gamma_hat", np.nan),
                    "theta_hat": res.get("theta_hat", np.nan),
                    "rho": res.get("rho", np.nan),
                    "n_exc": res.get("n_exc", 0),
                })
    comparison_df = pd.DataFrame(comparison_rows)

    if save_results:
        _plot_exp4_results(V, modes, R_tilde, acf_results, comparison_df, n_lags_acf)
        comparison_df.to_csv(RESULTS_DIR / "exp4_local_threshold_results.csv", index=False)
        print(f"  Saved table to {RESULTS_DIR}")

    return {
        "V": V,
        "R_tilde": R_tilde,
        "acf_results": acf_results,
        "fixed_theta_resid": fixed_theta_resid,
        "local_results": local_results,
        "comparison_df": comparison_df,
    }


def _compute_acf(x: np.ndarray, n_lags: int) -> np.ndarray:
    """Compute sample autocorrelation function."""
    x_centered = x - x.mean()
    n = len(x_centered)
    c0 = np.dot(x_centered, x_centered) / n
    if c0 == 0:
        return np.zeros(n_lags + 1)
    acf = np.array([np.dot(x_centered[:n-k], x_centered[k:]) / (n * c0) for k in range(n_lags + 1)])
    return acf


def _plot_exp4_results(V, modes, R_tilde, acf_results, comparison_df, n_lags_acf):
    """Generate and save Experiment 4 plots."""
    # Plot 1: Intraday volatility profiles
    fig, axes = plt.subplots(1, N_MODES, figsize=(4 * N_MODES, 4))
    fig.suptitle("Experiment 4: Intraday Volatility Profiles V_k(t_intra)", fontsize=12)
    t_intra = np.arange(V.shape[1])
    for k in range(N_MODES):
        axes[k].plot(t_intra, V[k], linewidth=0.8, color="steelblue")
        axes[k].set_title(f"Mode {k+1}")
        axes[k].set_xlabel("Within-day second")
        axes[k].set_ylabel("V_k")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_vol_profiles.png", dpi=100, bbox_inches="tight")
    plt.close()

    # Plot 2: ACF comparison
    fig, axes = plt.subplots(2, N_MODES, figsize=(4 * N_MODES, 8))
    fig.suptitle("Experiment 4: ACF of |R_k| (top) and |R_tilde_k| (bottom)", fontsize=12)
    lags = np.arange(n_lags_acf + 1)
    for k in range(N_MODES):
        axes[0, k].bar(lags, acf_results[k+1]["acf_raw"], color="steelblue", alpha=0.7)
        axes[0, k].set_title(f"Mode {k+1}: ACF(|R_k|)")
        axes[0, k].set_xlabel("Lag")
        axes[0, k].set_ylabel("ACF")
        axes[0, k].axhline(y=0, color="black", linewidth=0.5)

        axes[1, k].bar(lags, acf_results[k+1]["acf_deseas"], color="tomato", alpha=0.7)
        axes[1, k].set_title(f"Mode {k+1}: ACF(|R_tilde_k|)")
        axes[1, k].set_xlabel("Lag")
        axes[1, k].set_ylabel("ACF")
        axes[1, k].axhline(y=0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_acf_comparison.png", dpi=100, bbox_inches="tight")
    plt.close()

    # Plot 3: Local vs fixed Theta by mode and window
    if len(comparison_df) > 0:
        fig, axes = plt.subplots(1, N_MODES, figsize=(4 * N_MODES, 4))
        fig.suptitle("Experiment 4: Local-Threshold Theta-hat vs alpha (by mode)", fontsize=12)
        colors = {10000: "steelblue", 5000: "tomato"}
        for k in range(N_MODES):
            ax = axes[k]
            for W in WINDOW_SIZES:
                sub = comparison_df[(comparison_df["mode"] == k+1) & (comparison_df["window"] == W)].sort_values("alpha")
                if len(sub) > 0:
                    ax.plot(sub["alpha"], sub["theta_hat"], color=colors.get(W, "gray"),
                            marker='o', markersize=4, label=f"W={W}")
            ax.set_title(f"Mode {k+1}: Theta-hat")
            ax.set_xlabel("alpha")
            ax.set_ylabel("Theta")
            ax.set_ylim(0, 1.1)
            ax.axhline(y=1, color="black", linewidth=0.5)
            ax.legend(fontsize=7)
            ax.set_xscale("log")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "exp4_local_theta.png", dpi=100, bbox_inches="tight")
        plt.close()

    print(f"  Saved experiment 4 plots to {RESULTS_DIR}")


if __name__ == "__main__":
    results = run_exp4(save_results=True)
    print("\nExperiment 4 completed.")
    print("Fixed-threshold Theta on deseasonalized residuals:")
    for k, theta in results["fixed_theta_resid"].items():
        print(f"  Mode {k}: Theta={theta:.4f}")
