from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.data.preprocess import (clean_title, detect_companies, find_near_duplicates, is_noise,
                                 market_date, numbers_conflict, parse_timestamp, prepare_articles)
from src.utils.helpers import extract_numbers, load_config

COMPANIES = load_config()["companies"]


def test_clean_title_removes_source_suffix():
    assert clean_title("Infosys Q2 profit rises 13% - Moneycontrol", "Moneycontrol") == "Infosys Q2 profit rises 13%"
    assert clean_title("  TCS   wins deal - The Hindu BusinessLine") == "TCS wins deal"


def test_noise_filter():
    assert is_noise("TCS Share Price")
    assert is_noise("ICICI Bank Share Price - Live NSE: ICICIBANK Stock Price & Chart")
    assert is_noise("Stocks to watch today, November 16: Tata Motors PV, Eicher Motors and others")
    assert not is_noise("Tata Motors PV posts Rs 5,531-crore net loss in Q2 as JLR costs bite")


def test_parse_rss_timestamp_to_utc():
    dt = parse_timestamp("Mon, 16 Nov 2026 05:58:43 GMT")
    assert dt == datetime(2026, 11, 16, 5, 58, 43, tzinfo=timezone.utc)


def test_market_date_rules():
    # 10:00 IST Monday -> same day
    assert market_date(datetime(2026, 11, 16, 4, 30, tzinfo=timezone.utc)) == "2026-11-16"
    # 16:00 IST Monday (after close) -> Tuesday
    assert market_date(datetime(2026, 11, 16, 10, 30, tzinfo=timezone.utc)) == "2026-11-17"
    # Friday evening and Saturday -> Monday
    assert market_date(datetime(2026, 11, 13, 12, 0, tzinfo=timezone.utc)) == "2026-11-16"
    assert market_date(datetime(2026, 11, 14, 6, 0, tzinfo=timezone.utc)) == "2026-11-16"


def test_company_aliases():
    assert detect_companies("RIL shares hit record high", COMPANIES) == ["RELIANCE"]
    assert detect_companies("TaMo PV narrows Q2 loss", COMPANIES) == ["TMPV"]
    assert set(detect_companies("HDFC Bank and ICICI Bank to report Q3", COMPANIES)) == {"HDFCBANK", "ICICIBANK"}
    assert detect_companies("HDFC Life shares fall", COMPANIES) == []  # HDFC Life is not HDFC Bank


def test_numbers_ignore_quarters_and_years():
    assert extract_numbers("Q2 FY27: profit Rs 5,531 crore in 2026, up 2.5%") == {"5531", "2.5"}
    assert numbers_conflict("Infosys falls 4.84%", "Infosys jumps 5% after guidance hike")
    assert not numbers_conflict("Net loss Rs 5,531 crore", "Rs 5,531 Cr Q2 loss")


def test_prepare_articles_drops_exact_duplicates():
    raw = [
        {"title": "Infosys Q2 profit rises - A", "source": "A", "url": "u1",
         "published": "Mon, 16 Nov 2026 05:00:00 GMT", "company_id": "INFY"},
        {"title": "Infosys Q2 Profit Rises! - B", "source": "B", "url": "u2",
         "published": "Mon, 16 Nov 2026 06:00:00 GMT", "company_id": "INFY"},
    ]
    out = prepare_articles(raw, COMPANIES)
    assert len(out) == 1 and out[0]["market_date"] == "2026-11-16"


def test_near_duplicates_respect_threshold_and_numbers():
    df = pd.DataFrame({
        "article_id": ["a", "b", "c"],
        "title": ["Infosys profit up 13%", "Infosys reports 13% profit jump", "Infosys falls 4%"],
        "published_at": ["2026-11-16T05:00:00+00:00", "2026-11-16T06:00:00+00:00", "2026-11-16T07:00:00+00:00"],
    })
    # fake embeddings: a and b nearly identical, c also similar but its numbers differ
    emb = np.array([[1.0, 0.0], [0.99, 0.14], [0.95, 0.31]])
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    out = find_near_duplicates(df, emb, threshold=0.85, window_days=3)
    assert out == {"a": None, "b": "a", "c": None}
