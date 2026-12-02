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

CREATE TABLE IF NOT EXISTS events (
    article_id         TEXT PRIMARY KEY REFERENCES articles(article_id) ON DELETE CASCADE,
    event_type         TEXT,
    confidence         REAL,
    model_name         TEXT,
    company_id         TEXT,
    event_date         TEXT,          -- market date of the article
    extracted_evidence TEXT,          -- the headline the label was based on
    created_at         TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS novelty (
    article_id         TEXT PRIMARY KEY REFERENCES articles(article_id) ON DELETE CASCADE,
    novelty_score      REAL,           -- 1 - max similarity with earlier articles (same company)
    max_similarity     REAL,
    nearest_article_id TEXT,           -- the most similar earlier article
    novelty_label      TEXT,           -- new / update / repeat
    created_at         TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS narratives (
    narrative_id  TEXT PRIMARY KEY,    -- company_id + cluster number
    company_id    TEXT REFERENCES companies(company_id),
    topic_name    TEXT,                -- short title
    keywords      TEXT,                -- top c-TF-IDF terms
    description   TEXT,                -- summary of the narrative
    first_seen    TEXT,
    last_seen     TEXT,
    n_articles    INTEGER,
    avg_sentiment REAL,
    status        TEXT,                -- emerging / active / fading
    created_at    TEXT DEFAULT (datetime('now')),
    updated_at    TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS narrative_articles (
    narrative_id     TEXT REFERENCES narratives(narrative_id) ON DELETE CASCADE,
    article_id       TEXT REFERENCES articles(article_id) ON DELETE CASCADE,
    similarity_score REAL,             -- similarity to the narrative centre
    PRIMARY KEY (narrative_id, article_id)
);

CREATE TABLE IF NOT EXISTS summaries (
    target_type   TEXT,                -- narrative / article
    target_id     TEXT,
    summary       TEXT,
    summary_model TEXT,
    sources       TEXT,                -- JSON list of article_ids used
    numbers_check TEXT,                -- numbers in the summary not found in the sources ('' = ok)
    created_at    TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (target_type, target_id)
);

-- human labels made in the dashboard's Label view (gold data for training/evaluation)
CREATE TABLE IF NOT EXISTS labels (
    label_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    task       TEXT,                  -- 'event' or 'novelty'
    item_id    TEXT,                  -- article_id, or 'newer_id|older_id' for novelty pairs
    label      TEXT,
    labeler    TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE (task, item_id, labeler)
);

-- machine suggestions (LLM 'silver' labels) shown in the Label view
CREATE TABLE IF NOT EXISTS label_suggestions (
    task       TEXT,
    item_id    TEXT,
    label      TEXT,
    source     TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (task, item_id)
);

CREATE TABLE IF NOT EXISTS backfill_log (
    company_id TEXT,
    month      TEXT,                 -- YYYY-MM
    query      TEXT,
    items      INTEGER,              -- headlines returned by Google News
    new_rows   INTEGER,              -- new articles stored
    fetched_at TEXT DEFAULT (datetime('now')),
    PRIMARY KEY (company_id, month, query)
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT,                -- ISO timestamp, UTC
    finished_at TEXT,
    status      TEXT,                -- running / success / failed
    trigger     TEXT,                -- cli / dashboard
    options     TEXT,                -- JSON: which steps were run
    stats       TEXT,                -- JSON: counts and timings per step
    error       TEXT
);
"""


def db_path() -> Path:
    return project_path(load_config()["database"]["path"])


def get_connection(path: Path | None = None) -> sqlite3.Connection:
    path = path or db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)  # wait if another process (e.g. the backfill) is writing
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()
