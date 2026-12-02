"""Historical news backfill: Google News search month by month, going back N months.

Google News only returns ~100 items per search, so one search per company per month per
query gives far more history than a plain search. Progress is stored in backfill_log, so the
backfill can be stopped and restarted without fetching the same months again.

Run (from the project root):
    .venv\\Scripts\\python.exe -m src.data.backfill               # backfill, then process everything
    .venv\\Scripts\\python.exe -m src.data.backfill --retry-empty # retry months that returned nothing
    .venv\\Scripts\\python.exe -m src.data.backfill --no-process  # only collect
The dashboard's Pipeline view can start this in the background and shows its progress.
"""

import argparse
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

from src.data.collect_news import fetch_google_news
from src.data.preprocess import prepare_articles
from src.database import repository as repo
from src.database.models import get_connection, init_db
from src.utils.helpers import load_config, project_path

STATUS_FILE = project_path("data/backfill_status.json")
LOG_FILE = project_path("data/backfill.log")


def month_starts(months: int, today: date | None = None) -> list[date]:
    """First day of each of the last `months` months, newest first (current month excluded)."""
    today = today or date.today()
    y, m = today.year, today.month
    out = []
    for _ in range(months):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(date(y, m, 1))
    return out


def next_month(d: date) -> date:
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def write_status(**fields) -> None:
    fields["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    Path(STATUS_FILE).write_text(json.dumps(fields), encoding="utf-8")


def read_status() -> dict:
    try:
        return json.loads(Path(STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def done_keys(conn, retry_empty: bool) -> set[tuple[str, str, str]]:
    sql = "SELECT company_id, month, query FROM backfill_log"
    if retry_empty:
        sql += " WHERE items > 0"
    return {tuple(r) for r in conn.execute(sql).fetchall()}


def run_backfill(months: int | None = None, retry_empty: bool = False, process: bool = True, log=print) -> dict:
    cfg = load_config()
    bcfg = cfg["backfill"]
    months = months or bcfg["months"]
    companies = cfg["companies"]
    conn = get_connection()
    init_db(conn)
    repo.upsert_companies(conn, companies)

    done = done_keys(conn, retry_empty)
    jobs = [(c, m, q) for m in month_starts(months) for c in companies for q in c["queries"]
            if (c["id"], m.strftime("%Y-%m"), q) not in done]
    total = len(jobs)
    log(f"backfill: {months} months x {len(companies)} companies; {total} searches to do "
        f"({len(done)} already done)")
    stats = {"searches": 0, "items": 0, "new": 0, "empty": 0}
    empty_streak = 0
    write_status(state="running", done=0, total=total, **stats)

    for i, (c, m, q) in enumerate(jobs, 1):
        query = f"{q} after:{m.isoformat()} before:{next_month(m).isoformat()}"
        try:
            raw = fetch_google_news(query, c["id"])
        except Exception as ex:  # noqa: BLE001
            log(f"  ! {c['id']} {m:%Y-%m} '{q}': {ex}")
            raw = []
        new = repo.insert_articles(conn, prepare_articles(raw, companies)) if raw else 0
        conn.execute("INSERT OR REPLACE INTO backfill_log (company_id, month, query, items, new_rows) "
                     "VALUES (?, ?, ?, ?, ?)", (c["id"], m.strftime("%Y-%m"), q, len(raw), new))
        conn.commit()
        stats["searches"] += 1
        stats["items"] += len(raw)
        stats["new"] += new
        stats["empty"] += not raw
        log(f"  [{i}/{total}] {c['id']:<10} {m:%Y-%m}  {q:<34} {len(raw):3d} items  {new:3d} new")
        write_status(state="running", done=i, total=total, current=f"{c['name']} {m:%b %Y}", **stats)

        empty_streak = empty_streak + 1 if not raw else 0
        if empty_streak >= bcfg["backoff_after_empty"]:
            log(f"  {empty_streak} empty results in a row; pausing {bcfg['backoff_seconds']}s (rate limit?)")
            write_status(state="running", done=i, total=total, current="paused (rate limit)", **stats)
            time.sleep(bcfg["backoff_seconds"])
            empty_streak = 0
        time.sleep(bcfg["pause_seconds"])

    conn.close()
    log(f"backfill collected {stats['items']} headlines, {stats['new']} new, {stats['empty']} empty searches")

    if process:
        from src.pipeline import run

        write_status(state="processing", done=total, total=total, **stats)
        log("processing new articles (deduplicate, sentiment, entities, prices)…")
        run(skip_news=True, trigger="backfill", log=log)

    write_status(state="done", done=total, total=total, **stats)
    return stats


def progress_grid(conn) -> "pd.DataFrame":  # noqa: F821
    """Rows = company, columns = month, value = headlines found (for the dashboard)."""
    import pandas as pd

    df = pd.read_sql("SELECT company_id, month, SUM(items) AS items FROM backfill_log "
                     "GROUP BY company_id, month", conn)
    if df.empty:
        return df
    return df.pivot(index="company_id", columns="month", values="items").sort_index(axis=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="StockSage historical news backfill")
    p.add_argument("--months", type=int, help="months to go back (default from config)")
    p.add_argument("--retry-empty", action="store_true", help="retry searches that returned nothing")
    p.add_argument("--no-process", action="store_true", help="don't run sentiment/NER/etc afterwards")
    a = p.parse_args()

    def log(msg):
        print(msg, flush=True)

    try:
        run_backfill(months=a.months, retry_empty=a.retry_empty, process=not a.no_process, log=log)
    except Exception as ex:
        write_status(state="failed", error=str(ex))
        raise
