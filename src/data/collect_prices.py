"""Download daily stock prices with yfinance."""

import time

import pandas as pd
import yfinance as yf

from src.utils.helpers import load_config


def fetch_prices(ticker: str, period: str | None = None, interval: str | None = None,
                 retries: int = 3) -> pd.DataFrame:
    """Daily OHLCV prices. yfinance sometimes fails on network hiccups, so retry a few times."""
    cfg = load_config()["prices"]
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(ticker, period=period or cfg["period"], interval=interval or cfg["interval"],
                             progress=False, auto_adjust=True)
            if not df.empty:
                df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
                return df.dropna(subset=["Close"])
        except Exception as ex:  # noqa: BLE001
            print(f"  ! {ticker} attempt {attempt} failed: {ex}")
        time.sleep(3 * attempt)
    return pd.DataFrame()
