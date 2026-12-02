"""Clean raw articles, normalise timestamps, flag noise, and find duplicates."""

import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import pandas as pd

from src.utils.helpers import extract_numbers, load_config, normalize_text, sha1


# ---------------------------------------------------------------- cleaning
def clean_title(title: str, source: str = "") -> str:
    """Remove the ' - Source' suffix Google News adds, and tidy whitespace."""
    title = re.sub(r"\s+", " ", title or "").strip()
    if source and title.endswith(f" - {source}"):
        title = title[: -len(f" - {source}")]
    else:
        title = re.sub(r"\s+-\s+[^-]{2,40}$", "", title)  # generic fallback
    return title.strip()


def noise_reason(title: str) -> str | None:
    """Why a headline counts as noise (price page etc.), or None if it is real news."""
    cfg = load_config()["news"]
    t = title.lower().strip()
    if len(t.split()) < cfg["min_title_words"]:
        return f"fewer than {cfg['min_title_words']} words"
    for p in cfg["noise_patterns"]:
        if re.search(p, t):
            return f"matches pattern '{p}'"
    return None


def is_noise(title: str) -> bool:
    """True for price pages and other headlines that aren't real news."""
    return noise_reason(title) is not None


# ---------------------------------------------------------------- timestamps
def parse_timestamp(value: str) -> datetime | None:
    """Parse RSS (RFC 822) or ordinary date strings into a UTC datetime."""
    if not value or value == "nan":
        return None
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        ts = pd.to_datetime(value, errors="coerce", utc=False)
        if pd.isna(ts):
            return None
        dt = ts.to_pydatetime()
    if dt.tzinfo is None:
        # Datasets without a timezone: assume Indian time
        dt = dt.replace(tzinfo=timezone(timedelta(hours=load_config()["market"]["timezone_offset_hours"])))
    return dt.astimezone(timezone.utc)


def market_date(published_utc: datetime | None) -> str | None:
    """The trading day a piece of news can affect.
    News after market close (15:30 IST) or on a weekend counts for the next weekday.
    Exchange holidays are not handled yet."""
    if published_utc is None:
        return None
    cfg = load_config()["market"]
    local = published_utc + timedelta(hours=cfg["timezone_offset_hours"])
    hh, mm = map(int, cfg["close_time"].split(":"))
    day = local.date()
    if (local.hour, local.minute) >= (hh, mm):
        day += timedelta(days=1)
    while day.weekday() >= 5:  # Saturday=5, Sunday=6
        day += timedelta(days=1)
    return day.isoformat()


# ---------------------------------------------------------------- company detection
def matched_aliases(text: str, companies: list[dict]) -> dict[str, str]:
    """company_id -> the alias that matched in the text (whole-word match)."""
    t = text.lower()
    found = {}
    for c in companies:
        for a in c["aliases"]:
            if re.search(rf"\b{re.escape(a.lower())}\b", t):
                found[c["id"]] = a
                break
    return found


def detect_companies(text: str, companies: list[dict]) -> list[str]:
    """Company ids whose aliases appear in the text."""
    return list(matched_aliases(text, companies))


# ---------------------------------------------------------------- main step
def prepare_articles(raw: list[dict], companies: list[dict] | None = None) -> list[dict]:
    """Raw dicts -> rows ready for the articles table. Also drops exact duplicates in the batch."""
    companies = companies or load_config()["companies"]
    known_ids = {c["id"] for c in companies}
    out, seen = [], set()
    for r in raw:
        title = clean_title(r["title"], r.get("source", ""))
        if not title:
            continue
        company_ids = [r["company_id"]] if r.get("company_id") in known_ids else detect_companies(title, companies)
        published = parse_timestamp(r.get("published", ""))
        content_hash = sha1(normalize_text(title))
        for cid in company_ids:
            if (cid, content_hash) in seen:
                continue
            seen.add((cid, content_hash))
            out.append({
                "article_id": sha1(f"{cid}|{content_hash}"),
                "title": title,
                "content": r.get("content") or None,
                "source": r.get("source") or None,
                "url": r.get("url") or None,
                "published_at": published.isoformat() if published else None,
                "market_date": market_date(published),
                "company_id": cid,
                "content_hash": content_hash,
                "is_noise": int(is_noise(title)),
            })
    return out


# ---------------------------------------------------------------- near-duplicates
def numbers_conflict(a: str, b: str) -> bool:
    """True if both headlines contain numbers but share none -> probably different stories
    (e.g. 'falls 4.84%' vs 'jumps 5%'), even when the wording is similar."""
    na, nb = extract_numbers(a), extract_numbers(b)
    return bool(na and nb and not (na & nb))


def find_near_duplicates(df: pd.DataFrame, embeddings, threshold: float, window_days: int) -> dict[str, str | None]:
    """df: one company's articles sorted by published_at, with article_id/title/published_at.
    embeddings: normalised vectors in the same order (numpy array).
    Returns article_id -> id of the earlier article it repeats (or None if it's original)."""
    times = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    ids, titles = df["article_id"].tolist(), df["title"].tolist()
    sims = embeddings @ embeddings.T
    result: dict[str, str | None] = {}
    originals: list[int] = []  # indexes of articles that are not duplicates
    window = pd.Timedelta(days=window_days)
    for i in range(len(df)):
        best_j, best_s = None, threshold
        for j in originals:
            if pd.notna(times[i]) and pd.notna(times[j]) and times[i] - times[j] > window:
                continue
            if sims[i, j] >= best_s and not numbers_conflict(titles[i], titles[j]):
                best_j, best_s = j, sims[i, j]
        if best_j is None:
            originals.append(i)
            result[ids[i]] = None
        else:
            result[ids[i]] = ids[best_j]
    return result
