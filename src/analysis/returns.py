"""Daily returns and market-model abnormal returns."""

import numpy as np
import pandas as pd


def daily_returns(prices: pd.DataFrame) -> pd.Series:
    """prices: market_prices rows for one ticker -> simple daily returns indexed by date."""
    s = prices.set_index(pd.to_datetime(prices["timestamp"]))["close"].sort_index()
    return s.pct_change().dropna()


def align_to_trading_day(dates: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Move each date forward to the first trading day on or after it (handles exchange holidays)."""
    idx = trading_days.searchsorted(pd.to_datetime(dates).values, side="left")
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    ok = idx < len(trading_days)
    out[ok] = trading_days[idx[ok]]
    return out


def market_model_ar(stock: pd.Series, market: pd.Series, event_day: pd.Timestamp,
                    window=(-5, 5), estimation=(-130, -11), min_obs: int = 60) -> pd.Series | None:
    """Abnormal returns around one event day using the market model:
        R_stock = alpha + beta * R_market  (fitted on the estimation window before the event)
        AR      = R_stock - (alpha + beta * R_market)
    Returns AR indexed by relative day (-5..+5), or None if there is not enough history."""
    df = pd.concat([stock.rename("r"), market.rename("m")], axis=1, join="inner").dropna()
    if event_day not in df.index:
        return None
    t = df.index.get_loc(event_day)
    lo, hi = t + estimation[0], t + estimation[1]
    w0, w1 = t + window[0], t + window[1]
    if lo < 0 or w1 >= len(df):
        return None
    est = df.iloc[lo:hi + 1]
    if len(est) < min_obs:
        return None
    beta, alpha = np.polyfit(est["m"], est["r"], 1)
    win = df.iloc[w0:w1 + 1]
    ar = win["r"] - (alpha + beta * win["m"])
    ar.index = range(window[0], window[1] + 1)
    return ar
