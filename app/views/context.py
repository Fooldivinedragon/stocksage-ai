"""Shared state passed from main.py to every view."""

from dataclasses import dataclass
from datetime import date
from typing import Callable

import pandas as pd


@dataclass
class Context:
    companies: pd.DataFrame
    articles: pd.DataFrame
    prices: dict[str, pd.DataFrame]
    company_id: str | None
    start: date | None
    end: date | None
    hide_dups: bool
    hide_noise: bool
    reload: Callable[[], None]

    def filtered(self) -> pd.DataFrame:
        df = self.articles
        if df.empty or self.start is None:
            return df
        m = (df["market_date"].dt.date >= self.start) & (df["market_date"].dt.date <= self.end)
        if self.hide_dups:
            m &= df["duplicate_of"].isna()
        if self.hide_noise:
            m &= df["is_noise"] == 0
        return df[m]

    def company(self, company_id: str | None = None) -> pd.Series:
        return self.companies.set_index("company_id").loc[company_id or self.company_id]

    def prices_in_range(self, ticker: str) -> pd.DataFrame:
        p = self.prices.get(ticker, pd.DataFrame())
        if p.empty or self.start is None:
            return p
        return p[(p["timestamp"].dt.date >= self.start) & (p["timestamp"].dt.date <= self.end)]

    def range_text(self) -> str:
        return f"{self.start:%d %b %Y} – {self.end:%d %b %Y}" if self.start else ""
