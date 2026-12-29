# Eigenbasis-Rotated Return Modes: EVT Analysis of NYSE TAQ Data

## Overview

This repository implements the full analysis pipeline for studying extreme value
statistics of eigenbasis-rotated return modes constructed from high-frequency
NYSE Trade and Quote (TAQ) data. The methodology decomposes a panel of 479
liquid S&P 500 stock returns (2014, 1-second resolution) into PCA-whitened
modes and applies Extreme Value Theory (EVT) to characterize the tail behavior
of each mode.

### Four Core Experiments

| # | Experiment | Description |
|---|-----------|-------------|
| 1 | **PCA Whitening & Mode Construction** | Build the 479 × 5,430,952 normalized return panel, eigendecompose the correlation matrix, and compute rotated whitened mode series R_k(t). Validate (1/T) R R^T ≈ I. |
| 2 | **Tail Index Estimation (Hill Estimator)** | Fit the Hill estimator to both tails of each mode's empirical distribution. Estimate the tail exponent α_k and compare across modes. Examine how α varies with eigenvalue rank k. |
| 3 | **Block Maxima & GEV Fitting** | Apply the block maxima method (daily blocks) to each mode series. Fit the Generalized Extreme Value (GEV) distribution and extract shape parameter ξ_k (related to tail index by α = 1/ξ). |
| 4 | **Extremal Index Estimation** | Estimate the extremal index Θ_k for each mode using the intervals estimator. Θ < 1 indicates clustering of extremes (temporal dependence); Θ → 1 indicates near-independence. |

---

## Repository Structure

```
project/
├── data/
│   ├── __init__.py
│   ├── tickers.py          # 479-stock universe (Appendix A.1)
│   └── simulate_taq.py     # Synthetic TAQ generator for testing
├── src/
│   ├── __init__.py
│   ├── data_processing.py  # TAQ → 1-second midpoint returns → normalized panel
│   └── pca_whitening.py    # Correlation matrix → eigendecomposition → modes
├── exp/                    # Experiment scripts (Experiments 1–4)
├── tests/                  # Unit and integration tests
├── results/                # Output figures, tables, cached arrays
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Data Requirements

> ⚠️ **Proprietary Data**: The actual experiments require the **2014 NYSE Daily
> TAQ** dataset, which is proprietary and not included in this repository.

### Specifications

- **Source**: NYSE Daily Trade and Quote (TAQ), full year 2014
- **Universe**: 479 liquid S&P 500 stocks (see `data/tickers.py`, Appendix A.1)
- **Resolution**: 1-second midpoint prices derived from best bid/ask quotes
- **Retained window**: 09:40:00 – 15:45:00 ET (excludes first 10 min and last
  15 min of each session to avoid open/close auction distortions)
- **Retained days**: 248 full trading days (excludes NYSE holidays and three
  early-close dates: 2014-07-03, 2014-11-28, 2014-12-24)
- **Total observations**: T = 21,899 seconds/day × 248 days = **5,430,952**
- **Panel dimensions**: K = 479 stocks × T = 5,430,952 seconds

### Data Access

The NYSE Daily TAQ data can be licensed through:
- [NYSE Market Data](https://www.nyse.com/market-data/historical)
- [Wharton Research Data Services (WRDS)](https://wrds-www.wharton.upenn.edu/)

Place raw TAQ files under `data/raw/` (excluded from version control by
`.gitignore`).

---

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+ is recommended.

---

## How to Run Experiments

### With Real TAQ Data

Once TAQ data is available under `data/raw/`, run each experiment script from
the repository root:

```bash
# Experiment 1: Build return panel and PCA whitening
python exp/exp1_pca_whitening.py

# Experiment 2: Hill tail index estimation per mode
python exp/exp2_hill_estimator.py

# Experiment 3: Block maxima and GEV fitting
python exp/exp3_block_maxima_gev.py

# Experiment 4: Extremal index estimation
python exp/exp4_extremal_index.py
```

Results (figures and tables) are written to `results/`.

### With Synthetic Data (Testing)

All modules support a synthetic data path for development and CI testing.
The `data/simulate_taq.py` module generates return panels with similar
statistical properties to the actual TAQ data (factor structure, heavy tails,
intraday volatility seasonality):

```python
from data.simulate_taq import generate_synthetic_returns, synthetic_mode_series

# Generate a small synthetic return panel
returns, day_index = generate_synthetic_returns(
    n_stocks=20,
    n_days=10,
    n_factors=3,
    seed=42,
)

# Generate synthetic whitened modes (for EVT experiments)
modes = synthetic_mode_series(n_modes=5, n_days=10, seed=42)
```

Run the full test suite:

```bash
pytest tests/ -v
```

---

## Methodology Summary

### Step 1 — Return Panel Construction (`src/data_processing.py`)

1. For each stock and each retained trading day, resample tick-level quotes to
   a 1-second grid using the **last-observation (carry-forward)** rule.
2. Compute the **midpoint** m(t) = (bid(t) + ask(t)) / 2.
3. Compute **within-day log returns** G_k(t) = ln m_k(t+1) − ln m_k(t).
   Overnight returns are excluded.
4. **Normalize** each stock's return series to zero mean and unit variance:
   M_k(t) = (G_k(t) − ⟨G_k⟩) / σ_k.

### Step 2 — PCA Whitening (`src/pca_whitening.py`)

1. Form the **Pearson correlation matrix** C = (1/T) M M^T, size 479 × 479.
2. **Eigendecompose**: C = U Λ U^T via `scipy.linalg.eigh`.
3. Compute **rotated modes**: R = Λ^{−1/2} U^T M.
4. **Validate**: (1/T) R R^T ≈ I_{479}.

### Step 3 — EVT Analysis (Experiments 2–4)

Each row R_k(t) is treated as an i.i.d.-like time series for EVT analysis.
The first few modes (k = 1, 2, …) carry the most variance and exhibit the
most pronounced extreme behavior, reflecting market-wide and sector-level
co-movement.

---

## Key Parameters

| Symbol | Value | Description |
|--------|-------|-------------|
| K | 479 | Number of stocks |
| T_day | 21,899 | Retained seconds per trading day |
| N_days | 248 | Retained full trading days in 2014 |
| T | 5,430,952 | Total retained 1-second observations |
| α_k | estimated | Tail index of mode k |
| ξ_k | estimated | GEV shape parameter of mode k (ξ = 1/α) |
| Θ_k | estimated | Extremal index of mode k |

---

## Citation

If you use this code, please cite the associated paper (forthcoming).

---

## License

See `LICENSE` for details. The code is open source; the NYSE TAQ data is
subject to NYSE licensing terms.

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/01a0a8cd-de1e-7da1-b7a6-fd41a0622f09--extreme-value-analysis-for-finite-multivariate-and-correlated-systems-with-finan)) · **Paper:** [arXiv:2603.05260](https://arxiv.org/abs/2603.05260v2) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).
