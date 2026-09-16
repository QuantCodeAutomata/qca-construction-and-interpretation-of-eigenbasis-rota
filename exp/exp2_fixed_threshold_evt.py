"""
Experiment 2: Fixed-threshold peaks-over-threshold EVT for the first 5 modes.

For each mode k=1..5 and each tail (positive/negative):
- Sweep a grid of tail probabilities alpha
- Fit GPD by MLE, compute NRMSD and Ferro-Segers extremal index
- Select top-10 thresholds by lowest NRMSD and average estimates
- Reproduce Table 1 / Table 2 style summaries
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
# Dense alpha grid covering moderate to very high thresholds
ALPHA_GRID = np.concatenate([
    np.linspace(0.01, 0.005, 5),
    np.linspace(0.005, 0.001, 10),
    np.linspace(0.001, 0.0002, 10),
    [0.0001],
])
ALPHA_GRID = np.unique(np.round(ALPHA_GRID, 6))[::-1]  # descending (larger alpha = lower threshold)


def run_exp2(
    modes: np.ndarray = None,
    n_days: int = N_DAYS,
    t_day: int = T_DAY,
    alpha_grid: np.ndarray = ALPHA_GRID,
    n_best: int = 10,
    save_results: bool = True,
    seed: int = 42,
) -> dict:
    """
    Run Experiment 2: Fixed-threshold POT EVT analysis.

    Parameters
    ----------
    modes : np.ndarray, shape (5, T), optional
        Pre-computed mode series. If None, generates synthetic data.
    n_days : int
        Number of trading days.
    t_day : int
        Retained seconds per day.
    alpha_grid : np.ndarray
        Grid of tail probabilities.
    n_best : int
        Number of lowest-NRMSD thresholds to average over.
    save_results : bool
        Whether to save figures and tables.
    seed : int
        Random seed for synthetic data.

    Returns
    -------
    dict
        Summary tables and per-threshold results.
    """
    print(f"\n{'='*60}")
    print("Experiment 2: Fixed-Threshold POT EVT Analysis")
    print(f"{'='*60}")

    if modes is None:
        print("Generating synthetic mode series...")
        modes = synthetic_mode_series(n_modes=N_MODES, n_days=n_days, t_day=t_day, seed=seed)
    print(f"Mode series shape: {modes.shape}")
    print(f"Alpha grid: {len(alpha_grid)} levels from {alpha_grid.min():.4f} to {alpha_grid.max():.4f}")

    all_results = []
    tails = [("positive", 1.0), ("negative", -1.0)]

    for mode_idx in range(N_MODES):
        for tail_name, sign in tails:
            X = sign * modes[mode_idx]
            print(f"\n  Mode {mode_idx+1}, {tail_name} tail:")

            for alpha in alpha_grid:
                res = pot_analysis_single(X, alpha)
                res.update({
                    "mode": mode_idx + 1,
                    "tail": tail_name,
                    "alpha": alpha,
                })
                all_results.append(res)

            # Quick progress
            alpha_ex = alpha_grid[len(alpha_grid)//2]
            mid_res = next(r for r in all_results if r["mode"]==mode_idx+1 and r["tail"]==tail_name and r["alpha"]==alpha_ex)
            print(f"    gamma_hat(alpha={alpha_ex:.4f}) = {mid_res['gamma_hat']:.4f}, "
                  f"theta={mid_res['theta_hat']:.4f}, rho={mid_res['rho']:.4f}")

    df = pd.DataFrame(all_results)

    # Build summary table: average over 10 lowest-NRMSD thresholds
    print("\nBuilding summary tables (averaging over 10 best NRMSD thresholds)...")
    summary_rows = []
    for mode_idx in range(1, N_MODES + 1):
        for tail_name in ["positive", "negative"]:
            subset = df[(df["mode"] == mode_idx) & (df["tail"] == tail_name)].dropna(subset=["rho"])
            if len(subset) == 0:
                continue
            best_n = subset.nsmallest(n_best, "rho")
            summary_rows.append({
                "mode": mode_idx,
                "tail": tail_name,
                "gamma_mean": best_n["gamma_hat"].mean(),
                "gamma_std": best_n["gamma_hat"].std(),
                "theta_mean": best_n["theta_hat"].mean(),
                "theta_std": best_n["theta_hat"].std(),
                "n_best_thresholds": len(best_n),
            })

    summary_df = pd.DataFrame(summary_rows)
    print("\nSummary Table (mean ± std over 10 best NRMSD thresholds):")
    print(summary_df.to_string(index=False, float_format="%.4f"))

    if save_results:
        _plot_exp2_results(df, summary_df)
        summary_df.to_csv(RESULTS_DIR / "exp2_summary_table.csv", index=False)
        df.to_csv(RESULTS_DIR / "exp2_per_threshold_results.csv", index=False)
        print(f"  Saved tables to {RESULTS_DIR}")

    return {"per_threshold": df, "summary": summary_df}


def _plot_exp2_results(df: pd.DataFrame, summary_df: pd.DataFrame):
    """Generate threshold stability plots and Q-Q plots for Experiment 2."""
    n_cols = 2
    n_rows = N_MODES
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    fig.suptitle("Experiment 2: Threshold Stability Plots (gamma and Theta vs alpha)", fontsize=13)

    for mode_idx in range(1, N_MODES + 1):
        ax_g = axes[mode_idx - 1, 0]
        ax_t = axes[mode_idx - 1, 1]
        for tail_name, color in [("positive", "steelblue"), ("negative", "tomato")]:
            subset = df[(df["mode"] == mode_idx) & (df["tail"] == tail_name)].dropna(subset=["gamma_hat"])
            if len(subset) == 0:
                continue
            subset = subset.sort_values("alpha")
            ax_g.plot(subset["alpha"], subset["gamma_hat"], color=color, marker='o', markersize=3, label=tail_name)
            ax_t.plot(subset["alpha"], subset["theta_hat"], color=color, marker='o', markersize=3, label=tail_name)

        ax_g.set_title(f"Mode {mode_idx}: gamma-hat vs alpha")
        ax_g.set_xlabel("alpha")
        ax_g.set_ylabel("gamma")
        ax_g.axhline(y=0, color="black", linewidth=0.5)
        ax_g.legend()
        ax_g.set_xscale("log")

        ax_t.set_title(f"Mode {mode_idx}: Theta-hat vs alpha")
        ax_t.set_xlabel("alpha")
        ax_t.set_ylabel("Theta")
        ax_t.set_ylim(0, 1.1)
        ax_t.axhline(y=1, color="black", linewidth=0.5)
        ax_t.legend()
        ax_t.set_xscale("log")

    plt.tight_layout()
    outfile = RESULTS_DIR / "exp2_threshold_stability.png"
    plt.savefig(outfile, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outfile}")

    # Summary bar chart
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    fig2.suptitle("Experiment 2: Summary – Mean gamma and Theta (10 best NRMSD)", fontsize=12)

    for ax2, metric, label in [
        (axes2[0], "gamma_mean", "Mean gamma"),
        (axes2[1], "theta_mean", "Mean Theta"),
    ]:
        err_col = metric.replace("mean", "std")
        for tail_name, color in [("positive", "steelblue"), ("negative", "tomato")]:
            sub = summary_df[summary_df["tail"] == tail_name]
            x = sub["mode"].values + (0.15 if tail_name == "negative" else -0.15)
            ax2.bar(x, sub[metric], yerr=sub[err_col], width=0.3, color=color, alpha=0.7, label=tail_name, capsize=4)
        ax2.set_xlabel("Mode")
        ax2.set_ylabel(label)
        ax2.set_title(label)
        ax2.legend()
        ax2.set_xticks(range(1, N_MODES + 1))

    plt.tight_layout()
    outfile2 = RESULTS_DIR / "exp2_summary_bar.png"
    plt.savefig(outfile2, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outfile2}")


if __name__ == "__main__":
    results = run_exp2(save_results=True)
    print("\nExperiment 2 completed.")
    print("Summary table:")
    print(results["summary"].to_string(index=False, float_format="%.4f"))
