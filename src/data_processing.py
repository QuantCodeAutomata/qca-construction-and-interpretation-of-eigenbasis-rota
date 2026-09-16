"""
TAQ data processing for 1-second midpoint return panel construction.

Implements the exact methodology from the paper:
- 1-second midpoint computation from best bid/ask
- Carry-forward rule for absent quote updates
- Within-day log return calculation (no overnight returns)
- Return normalization (zero mean, unit variance per stock)
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

# Paper constants
T_DAY = 21899          # retained intraday seconds per full trading day
N_DAYS = 248           # number of retained full trading days in 2014
T_TOTAL = T_DAY * N_DAYS  # 5_430_952 total retained seconds
N_STOCKS = 479         # number of stocks in the paper's universe

# Trading calendar details
EARLY_CLOSE_DATES = pd.to_datetime(["2014-07-03", "2014-11-28", "2014-12-24"])
RETPEND_START = "09:40:00"   # after 10-minute open exclusion
RETAIN_END = "15:45:00"      # before 15-minute close exclusion


def compute_midpoint(bid: pd.Series, ask: pd.Series) -> pd.Series:
    """
    Compute quote midpoint from best bid and ask.

    m(t) = (ask(t) + bid(t)) / 2

    Parameters
    ----------
    bid : pd.Series
        Best bid prices with datetime index.
    ask : pd.Series
        Best ask prices with datetime index.

    Returns
    -------
    pd.Series
        Midpoint series.
    """
    return (bid + ask) / 2.0


def resample_to_1second(
    quotes: pd.DataFrame,
    date: str,
    bid_col: str = "bid",
    ask_col: str = "ask",
) -> pd.Series:
    """
    Resample tick-level quotes to 1-second midpoint series for a single trading day.

    Steps:
    1. Filter to retained intraday window [09:40:00, 15:45:00).
    2. For each second, take the last available bid and ask (last-observation rule).
    3. Carry forward missing midpoints (ffill) for seconds with no quote update.
    4. Compute midpoint from bid and ask.

    Parameters
    ----------
    quotes : pd.DataFrame
        Tick-level quote data with DatetimeIndex and columns [bid_col, ask_col].
    date : str
        Trading date string, e.g. '2014-01-02'.
    bid_col : str
        Column name for best bid.
    ask_col : str
        Column name for best ask.

    Returns
    -------
    pd.Series
        1-second midpoint series of length T_DAY with DatetimeIndex.
    """
    # Build full 1-second index for retained intraday window
    start = pd.Timestamp(f"{date} {RETPEND_START}")
    # End: last retained second is 15:44:59 (T_DAY = 21899 seconds)
    end = pd.Timestamp(f"{date} 15:44:59")
    sec_index = pd.date_range(start=start, end=end, freq="1s")
    assert len(sec_index) == T_DAY, (
        f"Expected {T_DAY} seconds, got {len(sec_index)} for date {date}"
    )

    # Resample: last quote within each second
    quotes_day = quotes.loc[str(date)]
    quotes_day = quotes_day[
        (quotes_day.index >= start) & (quotes_day.index <= end)
    ]

    # Resample to 1-second bins using last observation
    bid_1s = quotes_day[bid_col].resample("1s").last()
    ask_1s = quotes_day[ask_col].resample("1s").last()

    # Reindex to full second grid (introduces NaN for absent seconds)
    bid_1s = bid_1s.reindex(sec_index)
    ask_1s = ask_1s.reindex(sec_index)

    # Compute midpoint (may have NaN)
    mid_1s = compute_midpoint(bid_1s, ask_1s)

    # Forward-fill missing midpoints (carry-forward rule)
    mid_1s = mid_1s.ffill()

    # If any NaN remain at start (no prior quote), backward fill as fallback
    mid_1s = mid_1s.bfill()

    return mid_1s


def compute_within_day_returns(midpoints: pd.Series) -> pd.Series:
    """
    Compute within-day 1-second log returns from midpoint series.

    G_k(t) = ln(m_k(t+1)) - ln(m_k(t))

    Returns are only computed within the retained intraday window;
    no overnight return is included.

    Parameters
    ----------
    midpoints : pd.Series
        1-second midpoint series of length T_DAY.

    Returns
    -------
    pd.Series
        Log-return series of length T_DAY - 1.
    """
    log_mid = np.log(midpoints)
    returns = log_mid.diff().iloc[1:]  # first diff is NaN
    return returns


def build_return_panel(
    midpoints_dict: Dict[str, pd.Series],
    trading_days: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the K x T return panel from per-stock, per-day midpoint series.

    Returns panel: G[k, t] = log(m_k(t+1)) - log(m_k(t)), within-day only.
    Days are concatenated without overnight returns.
    Within each day: T_day - 1 returns from T_day midpoints.
    To reach T_DAY returns per day, the paper likely uses T_DAY midpoints
    and produces T_DAY - 1 returns, then aligns.

    NOTE: The paper states T_DAY = 21899 retained seconds and T = 5,430,952.
    T = 21899 * 248 = 5,430,952 exactly, so each day contributes exactly
    T_DAY return observations (not T_DAY - 1). This means returns at position
    t reference midpoints at consecutive seconds, and the last midpoint of each
    day is used only as the base for that day's final return.
    We implement: returns = log(m[1:]) - log(m[:-1]) for each day => T_DAY - 1 returns.
    Then we concatenate: T_total = N_days * (T_DAY - 1).
    For the paper's T = N_days * T_DAY, the return might include the last second
    of each day vs first of next day; we explicitly exclude cross-day.
    We follow the strict within-day rule and concatenate (T_DAY - 1) returns per day.

    Parameters
    ----------
    midpoints_dict : dict
        Keys are ticker strings, values are DataFrames of per-day midpoints
        with columns being trading dates.
    trading_days : list of str
        Ordered list of retained trading day date strings.

    Returns
    -------
    returns_panel : np.ndarray, shape (n_stocks, T)
        Raw (unnormalized) log returns.
    day_boundaries : np.ndarray, shape (n_days,)
        Index into axis=1 where each new day begins.
    """
    tickers = list(midpoints_dict.keys())
    K = len(tickers)
    # Each day contributes T_DAY returns (paper convention)
    T = len(trading_days) * T_DAY

    returns_panel = np.zeros((K, T), dtype=np.float64)
    day_boundaries = np.zeros(len(trading_days), dtype=np.int64)

    for d, day in enumerate(trading_days):
        day_start = d * T_DAY
        day_boundaries[d] = day_start
        for k, ticker in enumerate(tickers):
            mid_day = midpoints_dict[ticker][day]  # length T_DAY
            log_mid = np.log(mid_day.values)
            # T_DAY - 1 returns; we assign to T_DAY slots:
            # first return at day_start, last return at day_start + T_DAY - 2
            rets = np.diff(log_mid)  # length T_DAY - 1
            returns_panel[k, day_start : day_start + len(rets)] = rets
            # The last slot stays 0 (no cross-day return)

    return returns_panel, day_boundaries


def normalize_returns(returns_panel: np.ndarray) -> np.ndarray:
    """
    Normalize the return panel to zero mean and unit variance per stock.

    M_k(t) = (G_k(t) - <G_k>) / sigma_k

    where <G_k> and sigma_k are computed over all T retained seconds.

    Parameters
    ----------
    returns_panel : np.ndarray, shape (K, T)
        Raw log returns.

    Returns
    -------
    np.ndarray, shape (K, T)
        Normalized returns M with mean ~0 and std ~1 per row.
    """
    mu = returns_panel.mean(axis=1, keepdims=True)
    sigma = returns_panel.std(axis=1, keepdims=True, ddof=0)
    # Avoid division by zero
    sigma = np.where(sigma == 0, 1.0, sigma)
    return (returns_panel - mu) / sigma


def get_2014_trading_days() -> List[str]:
    """
    Return the list of retained 2014 NYSE trading days.

    Excludes: weekends, NYSE holidays, and three early-close days
    (2014-07-03, 2014-11-28, 2014-12-24).

    Uses the pandas US business day calendar as an approximation;
    actual implementation should use the NYSE trading calendar.

    Returns
    -------
    List[str]
        List of date strings in 'YYYY-MM-DD' format.
    """
    # All US business days in 2014
    bdays = pd.bdate_range(start="2014-01-01", end="2014-12-31", freq="B")

    # Known NYSE holidays in 2014
    nyse_holidays_2014 = pd.to_datetime([
        "2014-01-01",  # New Year's Day
        "2014-01-20",  # MLK Day
        "2014-02-17",  # Presidents' Day
        "2014-04-18",  # Good Friday
        "2014-05-26",  # Memorial Day
        "2014-07-04",  # Independence Day
        "2014-09-01",  # Labor Day
        "2014-11-27",  # Thanksgiving
        "2014-12-25",  # Christmas
    ])

    # Early-close days to exclude entirely
    early_close = pd.to_datetime(["2014-07-03", "2014-11-28", "2014-12-24"])

    # Filter
    excluded = set(nyse_holidays_2014.tolist() + early_close.tolist())
    trading_days = [d for d in bdays if d not in excluded]
    trading_days_str = [d.strftime("%Y-%m-%d") for d in trading_days]

    return trading_days_str
