# Repository Knowledge — Eigenbasis-Rotated Return Modes

## Project Purpose
EVT analysis of PCA-whitened eigenmodes from 479 liquid S&P 500 stocks using
2014 NYSE Daily TAQ data at 1-second resolution.

## Key Constants
- `T_DAY = 21899` — retained seconds per trading day (09:40:00–15:44:59)
- `N_DAYS = 248` — retained full trading days in 2014
- `T_TOTAL = 5_430_952` — total retained seconds (21899 × 248)
- `N_STOCKS = 479` — stocks in the universe (Appendix A.1)

## Directory Layout
```
data/          — tickers list, synthetic TAQ generator
src/           — core processing: data_processing.py, pca_whitening.py
exp/           — experiment scripts (Experiments 1–4)
tests/         — pytest test suite
results/       — figures and tables output
```

## Module Dependency Order
1. `data/tickers.py` → stock universe
2. `src/data_processing.py` → TAQ → 1-sec midpoints → normalized return panel
3. `src/pca_whitening.py` → correlation matrix → eigendecompose → modes R
4. Experiments 1–4 in `exp/` consume the above

## Synthetic Data for Testing
Use `data/simulate_taq.py`:
- `generate_synthetic_returns(n_stocks, n_days, t_day, n_factors, seed)` → `(returns, day_index)`
- `synthetic_mode_series(n_modes, n_days, t_day, seed)` → `modes`
Real TAQ data goes under `data/raw/` (gitignored).

## PCA Pipeline (verified working)
```python
from src.data_processing import normalize_returns
from src.pca_whitening import compute_correlation_matrix, eigendecompose, compute_modes, validate_whitening

M = normalize_returns(returns)          # (K, T), zero-mean unit-var per stock
C = compute_correlation_matrix(M)       # (K, K) Pearson correlation
lam, U = eigendecompose(C)             # descending eigenvalues, scipy.linalg.eigh
R = compute_modes(M, lam, U)           # (K, T) whitened modes
ok, err = validate_whitening(R)        # (1/T) R R^T ≈ I
```

## Early-Close Dates (exclude entirely)
`2014-07-03`, `2014-11-28`, `2014-12-24`

## NYSE Holidays 2014 (exclude)
Jan 1, Jan 20, Feb 17, Apr 18, May 26, Jul 4, Sep 1, Nov 27, Dec 25

## Dependencies
Install via `pip install -r requirements.txt`. Python 3.10+ recommended.
Key packages: numpy, pandas, scipy (eigh), scikit-learn, statsmodels, numba, pytest.
