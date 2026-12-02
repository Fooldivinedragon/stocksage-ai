"""Collect raw news: live Google News RSS, or a CSV dataset (e.g. from Kaggle).

Every raw article is a dict with: title, source, url, published (string), company_id.
"""

import html
import time
import urllib.parse

import feedparser
import pandas as pd

from src.utils.helpers import load_config


def fetch_google_news(query: str, company_id: str, limit: int | None = None) -> list[dict]:
    cfg = load_config()["news"]
    url = cfg["rss_url"].format(query=urllib.parse.quote(query))
    feed = feedparser.parse(url)
    rows = []
    for e in feed.entries[: limit or cfg["max_per_query"]]:
        rows.append({
            "title": html.unescape(e.get("title", "")),
            "source": e.get("source", {}).get("title", ""),
            "url": e.get("link", ""),
            "published": e.get("published", ""),
            "content": "",  # RSS only gives headlines; full text can be added later
            "company_id": company_id,
        })
    return rows


def collect_live_news(companies: list[dict] | None = None, pause: float = 1.0, log=print) -> list[dict]:
    """Run every search query in config.yaml for every company."""
    companies = companies or load_config()["companies"]
    rows = []
    for c in companies:
        n_before = len(rows)
        for q in c["queries"]:
            try:
                got = fetch_google_news(q, c["id"])
                rows.extend(got)
                log(f"  GET rss q=\"{q}\" -> {len(got)} items")
            except Exception as ex:  # noqa: BLE001 - one failed query shouldn't stop the run
                log(f"  ! query failed '{q}': {ex}")
            time.sleep(pause)  # be polite to the RSS server
        log(f"  {c['name']}: {len(rows) - n_before} raw headlines")
    return rows


# Column names commonly used by Kaggle news datasets
_COLUMN_GUESSES = {
    "title": ["title", "headline", "headlines", "news", "text"],
    "published": ["published", "published_at", "date", "datetime", "time", "publish_date"],
    "source": ["source", "publisher", "site"],
    "url": ["url", "link"],
    "content": ["content", "article", "body", "description", "summary"],
    "company": ["company", "ticker", "stock", "symbol"],
}


def load_news_csv(path: str, company_id: str | None = None) -> list[dict]:
    """Load a news CSV. Columns are guessed (title/headline, date, source, url, ...).
    If there is no company column and company_id isn't given, the company is detected
    later from the headline using the alias list."""
    df = pd.read_csv(path)
    lower = {c.lower(): c for c in df.columns}
    pick = {k: next((lower[g] for g in guesses if g in lower), None) for k, guesses in _COLUMN_GUESSES.items()}
    if not pick["title"]:
        raise ValueError(f"No title/headline column found in {path}. Columns: {list(df.columns)}")

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "title": str(r[pick["title"]]),
            "source": str(r[pick["source"]]) if pick["source"] else "csv",
            "url": str(r[pick["url"]]) if pick["url"] else "",
            "published": str(r[pick["published"]]) if pick["published"] else "",
            "content": str(r[pick["content"]]) if pick["content"] else "",
            "company_id": company_id or (str(r[pick["company"]]) if pick["company"] else None),
        })
    return rows
