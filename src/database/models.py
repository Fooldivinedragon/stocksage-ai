"""SQLite schema for StockSage AI (MVP tables)."""

import sqlite3
from pathlib import Path

from src.utils.helpers import load_config, project_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS companies (
    company_id   TEXT PRIMARY KEY,
    company_name TEXT NOT NULL,
    ticker       TEXT NOT NULL,
    exchange     TEXT,
    aliases      TEXT              -- JSON list
);

CREATE TABLE IF NOT EXISTS articles (
    article_id   TEXT PRIMARY KEY,  -- hash of company_id + content_hash
    title        TEXT NOT NULL,
    content      TEXT,
    source       TEXT,
    url          TEXT,
    published_at TEXT,              -- ISO timestamp, UTC
    market_date  TEXT,              -- trading day the news belongs to (YYYY-MM-DD)
    company_id   TEXT NOT NULL REFERENCES companies(company_id),
    content_hash TEXT NOT NULL,     -- hash of the normalised title (exact duplicates)
    is_noise     INTEGER DEFAULT 0, -- 1 = price page, not real news
    duplicate_of TEXT REFERENCES articles(article_id),  -- near-duplicate of an earlier article
    ner_done     INTEGER DEFAULT 0,
    collected_at TEXT DEFAULT (datetime('now')),
    UNIQUE (company_id, content_hash)
);
CREATE INDEX IF NOT EXISTS idx_articles_company_date ON articles(company_id, published_at);

CREATE TABLE IF NOT EXISTS sentiment (
    article_id      TEXT PRIMARY KEY REFERENCES articles(article_id) ON DELETE CASCADE,
    positive_score  REAL,
    negative_score  REAL,
    neutral_score   REAL,
    predicted_label TEXT,
    model_name      TEXT,
    created_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS entities (
    entity_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id        TEXT REFERENCES articles(article_id) ON DELETE CASCADE,
    entity_text       TEXT,
    entity_type       TEXT,          -- COMPANY (from alias list) or a spaCy label
    normalized_entity TEXT           -- company_id for COMPANY, cleaned text otherwise
);
CREATE INDEX IF NOT EXISTS idx_entities_article ON entities(article_id);

CREATE TABLE IF NOT EXISTS market_prices (
    ticker    TEXT,
    timestamp TEXT,                  -- trading date YYYY-MM-DD
    open      REAL,
    high      REAL,
    low       REAL,
    close     REAL,
    volume    INTEGER,
    PRIMARY KEY (ticker, timestamp)
);
"""


def db_path() -> Path:
    return project_path(load_config()["database"]["path"])


def get_connection(path: Path | None = None) -> sqlite3.Connection:
    path = path or db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
