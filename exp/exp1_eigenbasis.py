"""
Experiment 1: Construction and interpretation of eigenbasis-rotated return modes.

Reproduces the paper's dimensionality-reduction foundation:
1. Build normalized return panel (using synthetic data since actual TAQ is proprietary)
2. Compute correlation matrix and eigendecomposition
3. Construct whitened mode series R = Lambda^{-1/2} U^T M
4. Validate whitening: RR^T/T ≈ I
5. Interpret leading modes (market, sector)
6. Nonstationarity analysis via 10-day rolling windows
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from data.simulate_taq import synthetic_mode_series, generate_synthetic_returns
from src.pca_whitening import (
    compute_correlation_matrix,
    eigendecompose,
    compute_modes,
    validate_whitening,
    align_eigenvector_signs,
    rolling_window_pca,
)
from src.data_processing import normalize_returns, T_DAY, N_DAYS, T_TOTAL

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Use reduced dimensions for computational feasibility
N_STOCKS_TEST = 50   # Use 50 stocks for test; full run would use 479
N_DAYS_TEST = 20     # Use 20 days for test; full run would use 248
T_DAY_TEST = T_DAY   # Keep paper's T_day


def run_exp1(
    n_stocks: int = N_STOCKS_TEST,
    n_days: int = N_DAYS_TEST,
    t_day: int = T_DAY_TEST,
    seed: int = 42,
    save_results: bool = True,
) -> dict:
    """
    Run Experiment 1: Eigenbasis construction and interpretation.

    Parameters
    ----------
    n_stocks : int
        Number of stocks (paper uses 479; reduced for testing).
    n_days : int
        Number of trading days (paper uses 248; reduced for testing).
    t_day : int
        Retained seconds per day (paper: 21899).
    seed : int
        Random seed.
    save_results : bool
        Whether to save figures and artifacts.

    Returns
    -------
    dict
        Results including eigenvalues, eigenvectors, whitening error, modes.
    """
    print(f"\n{'='*60}")
    print("Experiment 1: Eigenbasis-Rotated Return Modes")
    print(f"{'='*60}")
    print(f"Parameters: K={n_stocks} stocks, N_days={n_days}, T_day={t_day}")
    print(f"Total observations per mode: T={n_days * t_day:,}")

    # Step 1: Generate synthetic return panel
    print("\nStep 1: Generating synthetic return panel...")
    raw_returns, day_index = generate_synthetic_returns(
        n_stocks=n_stocks, n_days=n_days, t_day=t_day, seed=seed
    )
    print(f"  Raw returns shape: {raw_returns.shape}")

    # Step 2: Normalize returns
    print("Step 2: Normalizing returns (zero mean, unit variance per stock)...")
    M = normalize_returns(raw_returns)
    print(f"  Normalized returns shape: {M.shape}")
    print(f"  Mean of means: {M.mean(axis=1).mean():.6f} (should be ~0)")
    print(f"  Mean of stds:  {M.std(axis=1).mean():.6f} (should be ~1)")

    # Step 3: Correlation matrix
    print("Step 3: Computing correlation matrix C = (1/T) M M^T...")
    C = compute_correlation_matrix(M)
    print(f"  C shape: {C.shape}")
    print(f"  C symmetry error: {np.max(np.abs(C - C.T)):.2e}")
    assert np.allclose(C, C.T, atol=1e-10), "Correlation matrix not symmetric"

    # Step 4: Eigendecomposition
    print("Step 4: Eigendecomposing C = U Lambda U^T...")
    eigenvalues, eigenvectors = eigendecompose(C)
    print(f"  Top 5 eigenvalues: {eigenvalues[:5]}")
    print(f"  Sum of eigenvalues (should ≈ K): {eigenvalues.sum():.4f}")
    print(f"  First eigenvalue fraction: {eigenvalues[0]/eigenvalues.sum():.4f}")

    # Step 5: Compute whitened modes
    print("Step 5: Computing whitened modes R = Lambda^{-1/2} U^T M...")
    R = compute_modes(M, eigenvalues, eigenvectors)
    print(f"  Mode matrix R shape: {R.shape}")

    # Step 6: Validate whitening
    print("Step 6: Validating whitening RR^T/T ≈ I...")
    is_whitened, frob_error = validate_whitening(R)
    print(f"  Whitening Frobenius error: {frob_error:.6f}")
    print(f"  Is whitened (tol=0.01): {is_whitened}")

    # Step 7: Interpret leading eigenvectors
    print("\nStep 7: Interpreting leading eigenvectors...")
    for k in range(min(3, n_stocks)):
        u_k = eigenvectors[:, k]
        print(f"  Mode {k+1}: lambda={eigenvalues[k]:.4f}, "
              f"mean(|u|)={np.abs(u_k).mean():.4f}, "
              f"fraction positive={np.mean(u_k > 0):.3f}")

    # Step 8: Nonstationarity via 10-day windows
    print("\nStep 8: Nonstationarity analysis (10-day windows)...")
    window_results = rolling_window_pca(M, n_days, t_day, window_days=10)
    n_windows = len(window_results)
    print(f"  Number of 10-day windows: {n_windows}")
    if n_windows > 0:
        ev0 = [w["eigenvalues"][0] for w in window_results]
        print(f"  Leading eigenvalue range: [{min(ev0):.3f}, {max(ev0):.3f}]")

    # Plots
    if save_results:
        _plot_exp1_results(
            eigenvalues, eigenvectors, R, window_results, n_stocks, n_days
        )

    results = {
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "R": R[:5],  # save first 5 modes
        "C": C,
        "whitening_frob_error": frob_error,
        "is_whitened": is_whitened,
        "window_results": window_results,
    }
    return results


def _plot_exp1_results(eigenvalues, eigenvectors, R, window_results, n_stocks, n_days):
    """Generate and save Experiment 1 plots."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Experiment 1: Eigenbasis-Rotated Return Modes", fontsize=13)

    # Plot 1: Eigenvalue spectrum
    ax = axes[0, 0]
    n_show = min(50, n_stocks)
    ax.bar(range(1, n_show + 1), eigenvalues[:n_show], color="steelblue", alpha=0.7)
    ax.set_xlabel("Mode index k")
    ax.set_ylabel("Eigenvalue λ_k")
    ax.set_title("Eigenvalue Spectrum (leading modes)")
    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="Random matrix (lambda=1)")
    ax.legend()

    # Plot 2: First 3 eigenvectors (loadings)
    ax = axes[0, 1]
    n_plot = min(30, n_stocks)
    for k in range(min(3, n_stocks)):
        ax.plot(range(n_plot), eigenvectors[:n_plot, k], label=f"Mode {k+1}", marker='o', markersize=3)
    ax.set_xlabel("Stock index")
    ax.set_ylabel("Loading U_{lk}")
    ax.set_title("First 3 Eigenvectors (loadings)")
    ax.legend()
    ax.axhline(y=0, color="black", linewidth=0.5)

    # Plot 3: First mode time series (short window)
    ax = axes[1, 0]
    t_show = min(500, R.shape[1])
    ax.plot(R[0, :t_show], color="steelblue", alpha=0.8, linewidth=0.5)
    ax.set_xlabel("Second (t)")
    ax.set_ylabel("R_1(t)")
    ax.set_title("Mode 1 Time Series (first 500 seconds)")

    # Plot 4: Rolling eigenvalue evolution (if windows available)
    ax = axes[1, 1]
    if len(window_results) > 1:
        n_ev_show = min(5, n_stocks)
        for k in range(n_ev_show):
            ev_k = [w["eigenvalues"][k] for w in window_results]
            ax.plot(ev_k, marker='o', markersize=4, label=f"Mode {k+1}")
        ax.set_xlabel("10-day window index")
        ax.set_ylabel("Eigenvalue")
        ax.set_title("Rolling 10-day Window Eigenvalue Evolution")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Insufficient windows", ha='center', transform=ax.transAxes)
        ax.set_title("Rolling 10-day Window (not enough days)")

    plt.tight_layout()
    outfile = RESULTS_DIR / "exp1_eigenbasis_results.png"
    plt.savefig(outfile, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {outfile}")


if __name__ == "__main__":
    results = run_exp1(save_results=True)
    print("\nExperiment 1 completed.")
    print(f"  Whitening Frobenius error: {results['whitening_frob_error']:.6f}")
    print(f"  First 5 eigenvalues: {results['eigenvalues'][:5]}")
