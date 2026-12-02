"""Narrative detection: group related articles about a company into narratives that develop over time.

Method (per company):
  1. sentence embeddings of clean headlines (no price pages, no repeats)
  2. distance = cosine distance + a time penalty (articles months apart rarely share a narrative)
  3. agglomerative clustering on that distance (average linkage, distance threshold)
  4. keep clusters with >= MIN_SIZE articles; label them with class-based TF-IDF keywords
  5. status from dates: emerging (started in the last 30 days), active, or fading
Titles and summaries are added by src/nlp/summarizer.py.
"""

import re

import numpy as np
import pandas as pd

from src.utils.helpers import strip_company

DIST_THRESHOLD = 0.55     # average cosine distance inside a narrative (~0.45+ similarity)
TIME_SCALE_DAYS = 45      # every 45 days apart adds 0.1 to the distance, so even identical
TIME_WEIGHT = 0.1         # stories ~8 months apart (e.g. Q1 results in two years) stay separate
TIME_CAP = 1.0
MIN_SIZE = 4

STOP_EXTRA = {"share", "shares", "stock", "stocks", "price", "prices", "crore", "rs", "cr", "ltd", "limited",
              "india", "indian", "nse", "bse", "today", "news", "check", "says", "said", "amid", "here", "know",
              "q1", "q2", "q3", "q4", "fy", "fy26", "fy27", "fy25", "yoy", "qoq", "per", "cent", "percent", "lakh",
              "sensex", "nifty", "market", "markets", "company", "firm", "update", "live", "latest", "key", "points"}


def time_aware_distance(emb: np.ndarray, days: np.ndarray) -> np.ndarray:
    cos = 1 - np.clip(emb @ emb.T, -1, 1)
    gap = np.abs(days[:, None] - days[None, :]) / TIME_SCALE_DAYS * TIME_WEIGHT
    return cos + np.minimum(gap, TIME_CAP)


def cluster(emb: np.ndarray, days: np.ndarray) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    if len(emb) < MIN_SIZE:
        return np.full(len(emb), -1)
    labels = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                     distance_threshold=DIST_THRESHOLD).fit_predict(time_aware_distance(emb, days))
    sizes = pd.Series(labels).value_counts()
    return np.array([lab if sizes[lab] >= MIN_SIZE else -1 for lab in labels])


def ctfidf_keywords(docs_by_cluster: dict[int, list[str]], stop: set[str], top_n: int = 6) -> dict[int, list[str]]:
    """Class-based TF-IDF (as in BERTopic): which words are frequent in this cluster but rare in others."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    keys = list(docs_by_cluster)
    joined = [" ".join(docs_by_cluster[k]) for k in keys]
    vec = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | stop), ngram_range=(1, 2), min_df=1,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z&\-]{2,}\b")
    tf = vec.fit_transform(joined).toarray().astype(float)
    tf = tf / np.maximum(tf.sum(1, keepdims=True), 1)
    avg_words = tf.sum() / len(keys) if len(keys) else 1
    idf = np.log(1 + (tf.sum() / len(keys)) / np.maximum(tf.sum(0), 1e-9)) if avg_words else 1
    score = tf * idf
    terms = vec.get_feature_names_out()
    out = {}
    for row, k in zip(score, keys):
        picked = []
        for idx in row.argsort()[::-1]:
            t = terms[idx]
            if row[idx] <= 0 or any(t in p or p in t for p in picked):
                continue
            picked.append(t)
            if len(picked) == top_n:
                break
        out[k] = picked
    return out


def status_for(first: pd.Timestamp, last: pd.Timestamp, now: pd.Timestamp) -> str:
    if (now - first).days <= 30:
        return "emerging"
    if (now - last).days <= 30:
        return "active"
    return "fading"


def detect_narratives(conn, embedder, companies: list[dict], log=print) -> list[dict]:
    """Recompute all narratives. Returns a list of narrative dicts (also stored in the database)."""
    all_narr = []
    now = pd.Timestamp.now(tz="UTC")
    for c in companies:
        df = pd.read_sql(
            """SELECT a.article_id, a.title, a.published_at, s.positive_score - s.negative_score AS net
               FROM articles a LEFT JOIN sentiment s ON s.article_id = a.article_id
               WHERE a.company_id = ? AND a.is_noise = 0 AND a.duplicate_of IS NULL
               AND a.published_at IS NOT NULL ORDER BY a.published_at""", conn, params=(c["id"],))
        conn.execute("DELETE FROM narratives WHERE company_id = ?", (c["id"],))
        if len(df) < MIN_SIZE:
            continue
        t = pd.to_datetime(df.published_at, utc=True)
        days = ((t - t.min()).dt.total_seconds() / 86400).to_numpy()
        emb = embedder.encode([strip_company(x, c["aliases"] + [c["name"]]) for x in df.title])
        df["cluster"] = cluster(emb, days)
        stop = STOP_EXTRA | {w.lower() for a in c["aliases"] + [c["name"]] for w in re.findall(r"\w+", a)}
        groups = {k: g for k, g in df[df.cluster >= 0].groupby("cluster")}
        kws = ctfidf_keywords({k: g.title.tolist() for k, g in groups.items()}, stop) if groups else {}

        for k, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            idx = g.index.to_numpy()
            centre = emb[idx].mean(0)
            centre /= np.linalg.norm(centre)
            sims = emb[idx] @ centre
            gt = pd.to_datetime(g.published_at, utc=True)
            nid = f"{c['id']}-{len(all_narr) + 1:04d}"
            n = {"narrative_id": nid, "company_id": c["id"], "keywords": ", ".join(kws.get(k, [])),
                 "topic_name": " · ".join(kws.get(k, [])[:3]) or "untitled",
                 "first_seen": gt.min().isoformat(), "last_seen": gt.max().isoformat(),
                 "n_articles": int(len(g)), "avg_sentiment": float(g.net.mean()) if g.net.notna().any() else None,
                 "status": status_for(gt.min(), gt.max(), now),
                 "articles": list(zip(g.article_id, map(float, sims))),
                 "headlines": [g.title.iloc[i] for i in np.argsort(-sims)][:15]}
            all_narr.append(n)
            conn.execute("""INSERT INTO narratives (narrative_id, company_id, topic_name, keywords, description,
                            first_seen, last_seen, n_articles, avg_sentiment, status)
                            VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)""",
                         (nid, c["id"], n["topic_name"], n["keywords"], n["first_seen"], n["last_seen"],
                          n["n_articles"], n["avg_sentiment"], n["status"]))
            conn.executemany("INSERT INTO narrative_articles (narrative_id, article_id, similarity_score) "
                             "VALUES (?, ?, ?)", [(nid, a, s) for a, s in n["articles"]])
        conn.commit()
        covered = int((df.cluster >= 0).sum())
        log(f"  {c['name']}: {len(groups)} narratives covering {covered}/{len(df)} articles")
    return all_narr
