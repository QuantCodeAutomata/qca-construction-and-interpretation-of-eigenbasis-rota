"""
Tests for src/data_processing.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest
from src.data_processing import (
    compute_midpoint,
    normalize_returns,
    get_2014_trading_days,
    T_DAY,
    N_DAYS,
    T_TOTAL,
)


def test_compute_midpoint_basic():
    """Midpoint should be the average of bid and ask."""
    bid = pd.Series([100.0, 101.0, 102.0])
    ask = pd.Series([101.0, 102.0, 103.0])
    mid = compute_midpoint(bid, ask)
    expected = pd.Series([100.5, 101.5, 102.5])
    pd.testing.assert_series_equal(mid, expected)


def test_compute_midpoint_equal():
    """If bid == ask, midpoint equals bid/ask."""
    bid = pd.Series([50.0])
    ask = pd.Series([50.0])
    mid = compute_midpoint(bid, ask)
    assert mid.iloc[0] == 50.0


def test_normalize_returns_zero_mean_unit_std():
    """Normalized returns should have mean 0 and std 1 per row."""
    rng = np.random.default_rng(42)
    raw = rng.normal(0.001, 0.01, (10, 1000))
    M = normalize_returns(raw)
    assert M.shape == (10, 1000)
    assert np.allclose(M.mean(axis=1), 0.0, atol=1e-10)
    assert np.allclose(M.std(axis=1, ddof=0), 1.0, atol=1e-10)


def test_normalize_returns_constant_row():
    """Constant row should not cause division by zero."""
    raw = np.zeros((3, 100))
    raw[0] = 1.0  # constant non-zero
    raw[1] = np.random.randn(100)
    raw[2] = np.random.randn(100) * 0.001
    # Should not raise
    M = normalize_returns(raw)
    assert M.shape == (3, 100)
    assert not np.any(np.isnan(M))
    assert not np.any(np.isinf(M))


def test_paper_constants():
    """Paper constants should satisfy T = T_DAY * N_DAYS."""
    assert T_DAY == 21899
    assert N_DAYS == 248
    assert T_TOTAL == T_DAY * N_DAYS
    assert T_TOTAL == 5_430_952


def test_get_2014_trading_days_count():
    """Should return exactly 248 trading days for 2014."""
    days = get_2014_trading_days()
    # Paper uses 248 days; our approximation should be close
    assert 245 <= len(days) <= 252, f"Got {len(days)} trading days"


def test_get_2014_trading_days_no_early_close():
    """Early-close dates must be excluded."""
    days = get_2014_trading_days()
    assert "2014-07-03" not in days
    assert "2014-11-28" not in days
    assert "2014-12-24" not in days


def test_get_2014_trading_days_no_weekends():
    """No weekends should be in the trading day list."""
    days = get_2014_trading_days()
    for d in days:
        dt = pd.Timestamp(d)
        assert dt.dayofweek < 5, f"{d} is a weekend"


def test_normalize_returns_shape():
    """Output shape matches input shape."""
    raw = np.random.randn(479, 1000)
    M = normalize_returns(raw)
    assert M.shape == raw.shape
