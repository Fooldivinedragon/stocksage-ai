"""Unit tests for backfill, novelty, narratives, summaries, market impact and RAG helpers.
They use small synthetic data, so they run fast and don't need the network or the database."""

from datetime import date

import numpy as np
import pandas as pd

from src.analysis.returns import align_to_trading_day, market_model_ar
from src.data.backfill import month_starts, next_month
from src.nlp.clustering import cluster, ctfidf_keywords, status_for
from src.nlp.novelty import label_for, score_company
from src.nlp.summarizer import numbers_not_in_sources
from src.rag.chatbot import format_sources
from src.rag.ingestion import chunk_words
from src.utils.helpers import strip_company
from src.utils.llm import normalise_citations, parse_json


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ---------------------------------------------------------------- backfill
def test_month_starts_go_back_from_previous_month():
    assert month_starts(3, today=date(2026, 2, 15)) == [date(2026, 1, 1), date(2025, 12, 1), date(2025, 11, 1)]
    assert next_month(date(2025, 12, 1)) == date(2026, 1, 1)


# ---------------------------------------------------------------- helpers
def test_strip_company_removes_aliases():
    assert strip_company("Tata Motors PV shares fall after Tata Motors' Q2", ["tata motors", "tata motors pv"]) \
        == "shares fall after ' Q2"
    assert strip_company("RIL", ["ril"]) == "RIL"  # never return an empty string


def test_llm_helpers():
    assert normalise_citations("Profit rose 【1】 and fell [2†L1-L3]") == "Profit rose [1] and fell [2]"
    assert parse_json('```json\n{"labels": {"0": "earnings"}}\n```') == {"labels": {"0": "earnings"}}


# ---------------------------------------------------------------- novelty
def test_novelty_labels_against_earlier_articles_only():
    df = pd.DataFrame({"article_id": ["a", "b", "c"],
                       "published_at": ["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", "2026-03-30T00:00:00Z"]})
    emb = unit([[1, 0], [0.99, 0.14], [1, 0]])
    rows = {r[0]: r for r in score_company(df, emb, lookback_days=30)}
    assert rows["a"][4] == "new" and rows["a"][1] == 1.0       # nothing earlier
    assert rows["b"][4] == "repeat" and rows["b"][3] == "a"    # near-identical to a
    assert rows["c"][4] == "new"                               # a and b are outside the 30-day window
    assert label_for(0.7) == "update"


# ---------------------------------------------------------------- narratives
def test_cluster_keeps_time_apart_and_drops_small_groups():
    emb = unit([[1, 0.02 * i] for i in range(5)] + [[1, 0.02 * i] for i in range(5)] + [[0, 1]])
    days = np.array([0, 1, 2, 3, 4, 400, 401, 402, 403, 404, 10])
    labels = cluster(emb, days)
    assert labels[0] == labels[4] != labels[5] == labels[9]  # same topic, a year apart -> two narratives
    assert labels[10] == -1                                  # lone article -> no narrative


def test_ctfidf_finds_distinctive_words():
    kws = ctfidf_keywords({0: ["jio ipo listing opens", "jio ipo subscribed"], 1: ["q2 profit falls", "profit margin falls"]},
                          stop=set())
    assert "jio" in " ".join(kws[0]) and "profit" in " ".join(kws[1])


def test_narrative_status():
    now = pd.Timestamp("2026-11-17", tz="UTC")
    assert status_for(pd.Timestamp("2026-11-01", tz="UTC"), now, now) == "emerging"
    assert status_for(pd.Timestamp("2026-06-01", tz="UTC"), pd.Timestamp("2026-11-10", tz="UTC"), now) == "active"
    assert status_for(pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-02-01", tz="UTC"), now) == "fading"


# ---------------------------------------------------------------- summaries
def test_numbers_check_flags_invented_numbers():
    src = ["Net loss of Rs 5,531 crore in Q2", "Shares fall 9%"]
    assert numbers_not_in_sources("Loss of Rs 5,531 crore; shares fell 9% [1][2]", src) == []
    assert numbers_not_in_sources("Loss of Rs 5,800 crore [1]", src) == ["5800"]


# ---------------------------------------------------------------- market impact
def test_market_model_recovers_abnormal_return():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2025-01-01", periods=200)
    mkt = pd.Series(rng.normal(0, 0.01, 200), index=days)
    stock = 0.0002 + 1.5 * mkt + pd.Series(rng.normal(0, 0.001, 200), index=days)
    event = days[170]
    stock[event] += 0.05                                   # a 5% surprise on the event day
    ar = market_model_ar(stock, mkt, event)
    assert abs(ar[0] - 0.05) < 0.005 and abs(ar[-3]) < 0.005


def test_align_to_trading_day_moves_holidays_forward():
    td = pd.DatetimeIndex(["2026-11-13", "2026-11-17"])     # 16 Nov missing (holiday)
    out = align_to_trading_day(pd.Series(["2026-11-16", "2026-11-13", "2026-11-20"]), td)
    assert list(out[:2]) == [pd.Timestamp("2026-11-17"), pd.Timestamp("2026-11-13")] and pd.isna(out[2])


# ---------------------------------------------------------------- RAG
def test_chunking_and_source_format():
    chunks = chunk_words(" ".join(f"w{i}" for i in range(500)), size=220, overlap=40)
    assert len(chunks) == 3 and chunks[1].split()[0] == "w180"
    text = format_sources([{"company": "Infosys", "date": "2026-10-16", "source": "Mint", "sentiment": "positive",
                            "event": "earnings", "text": "Infosys Q2 profit rises 13%"}])
    assert text.startswith("[1] (Infosys, 2026-10-16, Mint, sentiment positive, event earnings)")
