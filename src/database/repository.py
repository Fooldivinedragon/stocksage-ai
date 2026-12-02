"""All reads and writes to the database go through these functions."""

import json
import sqlite3

import pandas as pd


# ---------------------------------------------------------------- companies
def upsert_companies(conn: sqlite3.Connection, companies: list[dict]) -> None:
    conn.executemany(
        """INSERT INTO companies (company_id, company_name, ticker, exchange, aliases)
           VALUES (:id, :name, :ticker, :exchange, :aliases)
           ON CONFLICT(company_id) DO UPDATE SET
             company_name=excluded.company_name, ticker=excluded.ticker,
             exchange=excluded.exchange, aliases=excluded.aliases""",
        [{**c, "aliases": json.dumps(c["aliases"])} for c in companies],
    )
    conn.commit()


def load_companies(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM companies ORDER BY company_name", conn)


# ---------------------------------------------------------------- articles
ARTICLE_COLUMNS = ["article_id", "title", "content", "source", "url", "published_at",
                   "market_date", "company_id", "content_hash", "is_noise"]


def insert_articles(conn: sqlite3.Connection, articles: list[dict]) -> int:
    """Insert new articles; exact duplicates (same company + same normalised title) are skipped.
    Returns how many were new."""
    before = conn.total_changes
    conn.executemany(
        f"INSERT OR IGNORE INTO articles ({', '.join(ARTICLE_COLUMNS)}) "
        f"VALUES ({', '.join(':' + c for c in ARTICLE_COLUMNS)})",
        articles,
    )
    conn.commit()
    return conn.total_changes - before


def articles_for_dedup(conn: sqlite3.Connection, company_id: str) -> pd.DataFrame:
    return pd.read_sql(
        """SELECT article_id, title, published_at FROM articles
           WHERE company_id = ? AND is_noise = 0 ORDER BY published_at""",
        conn, params=(company_id,))


def set_duplicates(conn: sqlite3.Connection, company_id: str, pairs: dict[str, str | None]) -> None:
    """pairs: article_id -> article_id it duplicates (or None). Clears old flags first."""
    conn.execute("UPDATE articles SET duplicate_of = NULL WHERE company_id = ?", (company_id,))
    conn.executemany("UPDATE articles SET duplicate_of = ? WHERE article_id = ? AND company_id = ?",
                     [(dup, aid, company_id) for aid, dup in pairs.items()])
    conn.commit()


# ---------------------------------------------------------------- sentiment
def articles_without_sentiment(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(
        """SELECT a.article_id, a.title FROM articles a
           LEFT JOIN sentiment s ON s.article_id = a.article_id
           WHERE s.article_id IS NULL""", conn)


def save_sentiment(conn: sqlite3.Connection, rows: list[dict]) -> None:
    conn.executemany(
        """INSERT OR REPLACE INTO sentiment
           (article_id, positive_score, negative_score, neutral_score, predicted_label, model_name)
           VALUES (:article_id, :positive, :negative, :neutral, :label, :model_name)""", rows)
    conn.commit()


# ---------------------------------------------------------------- entities
def articles_without_entities(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql("SELECT article_id, title FROM articles WHERE ner_done = 0", conn)


def save_entities(conn: sqlite3.Connection, article_id: str, entities: list[dict]) -> None:
    conn.execute("DELETE FROM entities WHERE article_id = ?", (article_id,))
    conn.executemany(
        """INSERT INTO entities (article_id, entity_text, entity_type, normalized_entity)
           VALUES (?, ?, ?, ?)""",
        [(article_id, e["text"], e["type"], e["normalized"]) for e in entities])
    conn.execute("UPDATE articles SET ner_done = 1 WHERE article_id = ?", (article_id,))


# ---------------------------------------------------------------- prices
def upsert_prices(conn: sqlite3.Connection, ticker: str, df: pd.DataFrame) -> int:
    rows = [(ticker, idx.strftime("%Y-%m-%d"), float(r.Open), float(r.High), float(r.Low),
             float(r.Close), int(r.Volume)) for idx, r in df.iterrows()]
    conn.executemany(
        """INSERT OR REPLACE INTO market_prices (ticker, timestamp, open, high, low, close, volume)
           VALUES (?, ?, ?, ?, ?, ?, ?)""", rows)
    conn.commit()
    return len(rows)


def load_prices(conn: sqlite3.Connection, ticker: str) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM market_prices WHERE ticker = ? ORDER BY timestamp",
                     conn, params=(ticker,))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


# ---------------------------------------------------------------- pipeline runs
def start_run(conn: sqlite3.Connection, trigger: str, options: dict) -> int:
    cur = conn.execute(
        "INSERT INTO pipeline_runs (started_at, status, trigger, options) "
        "VALUES (strftime('%Y-%m-%dT%H:%M:%SZ','now'), 'running', ?, ?)",
        (trigger, json.dumps(options)))
    conn.commit()
    return cur.lastrowid


def finish_run(conn: sqlite3.Connection, run_id: int, status: str, stats: dict, error: str | None = None) -> None:
    conn.execute(
        "UPDATE pipeline_runs SET finished_at = strftime('%Y-%m-%dT%H:%M:%SZ','now'), status = ?, "
        "stats = ?, error = ? WHERE run_id = ?",
        (status, json.dumps(stats), error, run_id))
    conn.commit()


def load_runs(conn: sqlite3.Connection, limit: int = 20) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM pipeline_runs ORDER BY run_id DESC LIMIT ?", conn, params=(limit,))
    for col in ("started_at", "finished_at"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    df["stats"] = df["stats"].apply(lambda s: json.loads(s) if s else {})
    df["options"] = df["options"].apply(lambda s: json.loads(s) if s else {})
    return df


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    tables = ["companies", "articles", "sentiment", "entities", "market_prices", "pipeline_runs"]
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}


def inventory_by_company(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(
        """SELECT c.company_name AS company, c.ticker,
                  COUNT(a.article_id) AS stored,
                  SUM(a.is_noise) AS price_pages,
                  SUM(a.duplicate_of IS NOT NULL AND a.is_noise = 0) AS duplicates,
                  SUM(a.is_noise = 0 AND a.duplicate_of IS NULL) AS clean,
                  SUM(s.article_id IS NOT NULL) AS with_sentiment,
                  SUM(a.ner_done) AS with_entities,
                  MIN(a.published_at) AS oldest, MAX(a.published_at) AS newest,
                  (SELECT MAX(timestamp) FROM market_prices p WHERE p.ticker = c.ticker) AS last_price_date
           FROM companies c
           LEFT JOIN articles a ON a.company_id = c.company_id
           LEFT JOIN sentiment s ON s.article_id = a.article_id
           GROUP BY c.company_id ORDER BY c.company_name""", conn)


def top_sources(conn: sqlite3.Connection, limit: int = 12) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT COALESCE(source, 'unknown') AS source, COUNT(*) AS articles FROM articles "
        "GROUP BY 1 ORDER BY 2 DESC LIMIT ?", conn, params=(limit,))


def load_article(conn: sqlite3.Connection, article_id: str) -> dict | None:
    row = conn.execute(
        """SELECT a.*, s.positive_score, s.negative_score, s.neutral_score, s.predicted_label,
                  s.model_name, o.title AS original_title, o.source AS original_source,
                  o.published_at AS original_published_at
           FROM articles a
           LEFT JOIN sentiment s ON s.article_id = a.article_id
           LEFT JOIN articles o ON o.article_id = a.duplicate_of
           WHERE a.article_id = ?""", (article_id,)).fetchone()
    if row is None:
        return None
    art = dict(row)
    art["entities"] = [dict(r) for r in conn.execute(
        "SELECT entity_text, entity_type, normalized_entity FROM entities WHERE article_id = ?",
        (article_id,)).fetchall()]
    return art


# ---------------------------------------------------------------- labels
def save_label(conn: sqlite3.Connection, task: str, item_id: str, label: str, labeler: str) -> None:
    conn.execute("INSERT OR REPLACE INTO labels (task, item_id, label, labeler) VALUES (?, ?, ?, ?)",
                 (task, item_id, label, labeler))
    conn.commit()


def delete_last_label(conn: sqlite3.Connection, task: str, labeler: str) -> None:
    conn.execute("DELETE FROM labels WHERE label_id = (SELECT MAX(label_id) FROM labels WHERE task = ? "
                 "AND labeler = ?)", (task, labeler))
    conn.commit()


def load_labels(conn: sqlite3.Connection, task: str) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM labels WHERE task = ? ORDER BY label_id DESC", conn, params=(task,))


def next_event_items(conn: sqlite3.Connection, labeler: str, limit: int = 1) -> pd.DataFrame:
    """Unlabelled (by this labeler) clean articles. A fixed pseudo-random order means every labeler
    sees the same items first, which creates an overlap set for measuring agreement."""
    return pd.read_sql(
        """SELECT a.article_id, a.title, a.source, a.published_at, a.company_id, c.company_name,
                  s.label AS suggestion, e.event_type AS model_label
           FROM articles a
           JOIN companies c ON c.company_id = a.company_id
           LEFT JOIN label_suggestions s ON s.item_id = a.article_id AND s.task = 'event'
           LEFT JOIN events e ON e.article_id = a.article_id
           WHERE a.is_noise = 0 AND a.duplicate_of IS NULL
             AND a.article_id NOT IN (SELECT item_id FROM labels WHERE task = 'event' AND labeler = ?)
           ORDER BY (s.label IS NULL), substr(a.content_hash, 3, 6)
           LIMIT ?""", conn, params=(labeler, limit))


# ---------------------------------------------------------------- dashboard reads
def load_articles_with_sentiment(conn: sqlite3.Connection, company_id: str | None = None) -> pd.DataFrame:
    sql = """
        SELECT a.article_id, a.company_id, c.company_name, a.title, a.source, a.url,
               a.published_at, a.market_date, a.is_noise, a.duplicate_of,
               s.positive_score, s.negative_score, s.neutral_score, s.predicted_label,
               ev.event_type, nv.novelty_score, nv.novelty_label,
               (SELECT group_concat(DISTINCT e.entity_text || ' [' || e.entity_type || ']')
                  FROM entities e WHERE e.article_id = a.article_id) AS entities
        FROM articles a
        JOIN companies c ON c.company_id = a.company_id
        LEFT JOIN sentiment s ON s.article_id = a.article_id
        LEFT JOIN events ev ON ev.article_id = a.article_id
        LEFT JOIN novelty nv ON nv.article_id = a.article_id
    """
    params: tuple = ()
    if company_id:
        sql += " WHERE a.company_id = ?"
        params = (company_id,)
    df = pd.read_sql(sql + " ORDER BY a.published_at DESC", conn, params=params)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df["market_date"] = pd.to_datetime(df["market_date"], errors="coerce")
    # net sentiment: +1 fully positive, -1 fully negative
    df["net_sentiment"] = df["positive_score"] - df["negative_score"]
    return df
