"""Run the StockSage MVP pipeline:

    news -> clean -> store -> deduplicate -> FinBERT sentiment -> NER -> prices

Usage (from the project root):
    .venv\\Scripts\\python.exe -m src.pipeline                 # live news + prices
    .venv\\Scripts\\python.exe -m src.pipeline --csv data\\raw\\news.csv   # add a dataset too
    .venv\\Scripts\\python.exe -m src.pipeline --skip-news     # only process / refresh prices
Running it again only adds new articles; old results are kept.
"""

import argparse
import time

from src.database import repository as repo
from src.database.models import db_path, get_connection, init_db
from src.utils.helpers import load_config


def step(title: str):
    print(f"\n== {title}")
    return time.time()


def run(csv: str | None = None, skip_news: bool = False, skip_prices: bool = False) -> None:
    cfg = load_config()
    companies = cfg["companies"]
    conn = get_connection()
    init_db(conn)
    repo.upsert_companies(conn, companies)

    # 1. collect + clean + store
    if not skip_news or csv:
        from src.data.collect_news import collect_live_news, load_news_csv
        from src.data.preprocess import prepare_articles

        t = step("Collecting news")
        raw = [] if skip_news else collect_live_news(companies)
        if csv:
            raw += load_news_csv(csv)
            print(f"  + {csv}")
        articles = prepare_articles(raw, companies)
        new = repo.insert_articles(conn, articles)
        noise = sum(a["is_noise"] for a in articles)
        print(f"  {len(raw)} raw -> {len(articles)} after exact-duplicate removal "
              f"({noise} flagged as price pages) -> {new} new in database  [{time.time() - t:.0f}s]")

    # 2. near-duplicates (same story, different wording)
    from src.data.preprocess import find_near_duplicates
    from src.nlp.embeddings import Embedder

    t = step("Finding near-duplicate articles")
    embedder = Embedder()
    total_dups = 0
    for c in companies:
        df = repo.articles_for_dedup(conn, c["id"])
        if df.empty:
            continue
        pairs = find_near_duplicates(df, embedder.encode(df.title.tolist()),
                                     cfg["dedup"]["similarity_threshold"], cfg["dedup"]["window_days"])
        repo.set_duplicates(conn, c["id"], pairs)
        dups = sum(v is not None for v in pairs.values())
        total_dups += dups
        print(f"  {c['name']:22s} {len(df):4d} articles, {dups:3d} near-duplicates")
    print(f"  total near-duplicates: {total_dups}  [{time.time() - t:.0f}s]")

    # 3. sentiment
    todo = repo.articles_without_sentiment(conn)
    t = step(f"FinBERT sentiment ({len(todo)} new articles)")
    if len(todo):
        from src.nlp.sentiment import FinBertSentiment

        model = FinBertSentiment()
        preds = model.predict(todo.title.tolist())
        repo.save_sentiment(conn, [{"article_id": a, **p, "model_name": model.model_name}
                                   for a, p in zip(todo.article_id, preds)])
    print(f"  done  [{time.time() - t:.0f}s]")

    # 4. entities
    todo = repo.articles_without_entities(conn)
    t = step(f"Entity extraction ({len(todo)} new articles)")
    if len(todo):
        from src.nlp.ner import EntityExtractor

        ner = EntityExtractor(companies=companies)
        for aid, title in zip(todo.article_id, todo.title):
            repo.save_entities(conn, aid, ner.extract(title))
        conn.commit()
    print(f"  done  [{time.time() - t:.0f}s]")

    # 5. prices
    if not skip_prices:
        from src.data.collect_prices import fetch_prices

        t = step("Downloading stock prices")
        for c in companies:
            df = fetch_prices(c["ticker"])
            n = repo.upsert_prices(conn, c["ticker"], df) if not df.empty else 0
            print(f"  {c['ticker']:14s} {n:4d} days" + ("" if n else "  ! no data"))
        print(f"  [{time.time() - t:.0f}s]")

    counts = {tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
              for tbl in ["companies", "articles", "sentiment", "entities", "market_prices"]}
    print(f"\nDatabase {db_path()}:\n  " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="StockSage MVP pipeline")
    p.add_argument("--csv", help="news CSV dataset to load as well (e.g. from Kaggle)")
    p.add_argument("--skip-news", action="store_true", help="don't fetch live news")
    p.add_argument("--skip-prices", action="store_true", help="don't download prices")
    a = p.parse_args()
    run(csv=a.csv, skip_news=a.skip_news, skip_prices=a.skip_prices)
