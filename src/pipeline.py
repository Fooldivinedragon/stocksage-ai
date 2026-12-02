"""Run the StockSage MVP pipeline:

    news -> clean -> store -> deduplicate -> FinBERT sentiment -> NER -> prices

Usage (from the project root):
    .venv\\Scripts\\python.exe -m src.pipeline                 # live news + prices
    .venv\\Scripts\\python.exe -m src.pipeline --csv data\\raw\\news.csv   # add a dataset too
    .venv\\Scripts\\python.exe -m src.pipeline --skip-news     # only process / refresh prices
Running it again only adds new articles; old results are kept.
The dashboard's Pipeline page calls run() too, with its own log/on_stage callbacks.
Every run is recorded in the pipeline_runs table.
"""

import argparse
import time
import traceback

from src.database import repository as repo
from src.database.models import db_path, get_connection, init_db
from src.utils.helpers import load_config

STAGES = ["collect", "clean", "deduplicate", "sentiment", "entities", "events", "novelty",
          "narratives", "prices", "index", "impact"]


def run(csv: str | None = None, skip_news: bool = False, skip_prices: bool = False,
        company_ids: list[str] | None = None, trigger: str = "cli", summarize: bool = True,
        log=print, on_stage=None) -> dict:
    """Run the pipeline and return its stats.

    log(message)                       -> progress text
    on_stage(stage, status, detail)    -> status is 'running' / 'done' / 'skipped' / 'failed'
    """
    on_stage = on_stage or (lambda *a: None)
    log_lines: list[str] = []
    outer_log = log

    def log(msg: str):  # keep a copy of the log so the dashboard can show it later
        log_lines.append(msg)
        outer_log(msg)

    cfg = load_config()
    companies = [c for c in cfg["companies"] if not company_ids or c["id"] in company_ids]
    conn = get_connection()
    init_db(conn)
    repo.upsert_companies(conn, cfg["companies"])

    options = {"csv": csv, "skip_news": skip_news, "skip_prices": skip_prices,
               "companies": [c["id"] for c in companies]}
    run_id = repo.start_run(conn, trigger, options)
    stats: dict = {"durations": {}, "per_company": {c["id"]: {} for c in companies}}
    current = None

    def begin(stage):
        nonlocal current
        current = stage
        on_stage(stage, "running", "")
        log(f"\n[{stage}]")
        return time.time()

    def end(stage, t0, detail):
        stats["durations"][stage] = round(time.time() - t0, 1)
        on_stage(stage, "done", detail)
        log(f"  done: {detail} ({stats['durations'][stage]}s)")

    try:
        log(f"run #{run_id} started · {len(companies)} companies · db {db_path().name}")

        # 1-2. collect + clean + store
        if not skip_news or csv:
            from src.data.collect_news import collect_live_news, load_news_csv
            from src.data.preprocess import prepare_articles

            t = begin("collect")
            raw = [] if skip_news else collect_live_news(companies, log=log)
            if csv:
                rows = load_news_csv(csv)
                log(f"  loaded {len(rows)} rows from {csv}")
                raw += rows
            for c in companies:
                stats["per_company"][c["id"]]["raw"] = sum(r["company_id"] == c["id"] for r in raw)
            stats["raw"] = len(raw)
            end("collect", t, f"{len(raw)} raw headlines")

            t = begin("clean")
            articles = prepare_articles(raw, companies)
            stats["prepared"] = len(articles)
            stats["exact_duplicates"] = len(raw) - len(articles)
            stats["noise"] = sum(a["is_noise"] for a in articles)
            log(f"  removed {stats['exact_duplicates']} exact duplicates, "
                f"flagged {stats['noise']} price pages")
            stats["new"] = repo.insert_articles(conn, articles)
            log(f"  {stats['new']} new articles stored, {len(articles) - stats['new']} already in database")
            end("clean", t, f"{stats['new']} new stored")
        else:
            on_stage("collect", "skipped", "")
            on_stage("clean", "skipped", "")

        # 3. near-duplicates (same story, different wording)
        from src.data.preprocess import find_near_duplicates
        from src.nlp.embeddings import Embedder

        t = begin("deduplicate")
        log(f"  loading {cfg['models']['embeddings']}")
        embedder = Embedder()
        total = 0
        for c in companies:
            df = repo.articles_for_dedup(conn, c["id"])
            if df.empty:
                continue
            pairs = find_near_duplicates(df, embedder.encode(df.title.tolist()),
                                         cfg["dedup"]["similarity_threshold"], cfg["dedup"]["window_days"])
            repo.set_duplicates(conn, c["id"], pairs)
            dups = sum(v is not None for v in pairs.values())
            stats["per_company"][c["id"]]["near_duplicates"] = dups
            total += dups
            log(f"  {c['name']}: {len(df)} articles compared, {dups} repeats")
        stats["near_duplicates"] = total
        end("deduplicate", t, f"{total} repeated stories")

        # 4. sentiment
        todo = repo.articles_without_sentiment(conn)
        t = begin("sentiment")
        if len(todo):
            from src.nlp.sentiment import FinBertSentiment

            log(f"  loading {cfg['models']['sentiment']}")
            model = FinBertSentiment()
            preds = model.predict(todo.title.tolist())
            repo.save_sentiment(conn, [{"article_id": a, **p, "model_name": model.model_name}
                                       for a, p in zip(todo.article_id, preds)])
            counts = {k: sum(p["label"] == k for p in preds) for k in ("positive", "neutral", "negative")}
            log(f"  {counts['positive']} positive, {counts['neutral']} neutral, {counts['negative']} negative")
        stats["sentiment_new"] = len(todo)
        end("sentiment", t, f"{len(todo)} articles scored")

        # 5. entities
        todo = repo.articles_without_entities(conn)
        t = begin("entities")
        n_ents = 0
        if len(todo):
            from src.nlp.ner import EntityExtractor

            log(f"  loading spaCy {cfg['models']['spacy']}")
            ner = EntityExtractor(companies=cfg["companies"])
            for aid, title in zip(todo.article_id, todo.title):
                ents = ner.extract(title)
                n_ents += len(ents)
                repo.save_entities(conn, aid, ents)
            conn.commit()
        stats["entities_new"] = n_ents
        end("entities", t, f"{n_ents} entities from {len(todo)} articles")

        # 6. events
        from src.nlp.event_classifier import classify_articles

        t = begin("events")
        n_ev = classify_articles(conn, embedder, only_missing=True, log=log)
        stats["events_new"] = n_ev
        end("events", t, f"{n_ev} articles classified")

        # 7. novelty
        from src.nlp.novelty import compute_novelty

        t = begin("novelty")
        nov = compute_novelty(conn, embedder, cfg["companies"], log=log)
        stats["novelty"] = nov
        end("novelty", t, f"{nov['new']} new · {nov['update']} updates · {nov['repeat']} repeats")

        # 8. narratives + summaries
        from src.nlp.clustering import detect_narratives
        from src.nlp.summarizer import summarise

        t = begin("narratives")
        narratives = detect_narratives(conn, embedder, cfg["companies"], log=log)
        if summarize:
            sm = summarise(conn, narratives, log=log)
            stats["summaries"] = sm
        stats["narratives"] = len(narratives)
        end("narratives", t, f"{len(narratives)} narratives")

        # 6. prices
        if not skip_prices:
            from src.data.collect_prices import fetch_prices

            t = begin("prices")
            rows = 0
            for c in companies:
                df = fetch_prices(c["ticker"])
                n = repo.upsert_prices(conn, c["ticker"], df) if not df.empty else 0
                rows += n
                stats["per_company"][c["id"]]["price_days"] = n
                log(f"  {c['ticker']}: {n} trading days" + ("" if n else "  ! no data"))
            bench = cfg["prices"].get("benchmark")
            if bench:  # market index, needed for abnormal returns
                df = fetch_prices(bench)
                n = repo.upsert_prices(conn, bench, df) if not df.empty else 0
                rows += n
                log(f"  {bench} (benchmark): {n} trading days")
            stats["price_rows"] = rows
            end("prices", t, f"{rows} daily rows")
        else:
            on_stage("prices", "skipped", "")

        # 10. search index for the chatbot
        from src.rag.ingestion import build_index

        t = begin("index")
        idx = build_index(conn, log=log)
        stats["index"] = idx
        end("index", t, f"{idx['headlines']} headlines · {idx['document_chunks']} doc chunks")

        # 11. market impact analysis
        from src.analysis.event_study import run_analysis

        t = begin("impact")
        rep = run_analysis(conn)
        stats["impact_news_days"] = rep["news_days"]
        end("impact", t, f"{rep['news_days']} news days analysed")

        stats["totals"] = repo.table_counts(conn)
        log(f"\nrun #{run_id} finished · " + ", ".join(f"{k}={v}" for k, v in stats["totals"].items()))
        stats["log"] = log_lines
        repo.finish_run(conn, run_id, "success", stats)
        return stats

    except Exception as ex:
        if current:
            on_stage(current, "failed", str(ex))
        log(f"\n! run #{run_id} failed in {current}: {ex}")
        stats["log"] = log_lines
        repo.finish_run(conn, run_id, "failed", stats, traceback.format_exc())
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="StockSage MVP pipeline")
    p.add_argument("--csv", help="news CSV dataset to load as well (e.g. from Kaggle)")
    p.add_argument("--skip-news", action="store_true", help="don't fetch live news")
    p.add_argument("--skip-prices", action="store_true", help="don't download prices")
    p.add_argument("--no-summaries", action="store_true", help="don't call the LLM for narrative summaries")
    a = p.parse_args()
    run(csv=a.csv, skip_news=a.skip_news, skip_prices=a.skip_prices, summarize=not a.no_summaries)
