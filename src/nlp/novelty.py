"""Novelty detection: is an article new, an update to an earlier story, or a repeat?

novelty_score = 1 - (max cosine similarity with EARLIER articles about the same company
                     within the look-back window)
Labels: repeat (similarity >= repeat threshold), update (>= update threshold), new (below).
This is the blueprint's baseline; the Label view can collect human judgements to evaluate it.
"""

import numpy as np
import pandas as pd

from src.utils.helpers import strip_company

LOOKBACK_DAYS = 30
REPEAT_T, UPDATE_T = 0.85, 0.65   # similarity computed with company names removed


def label_for(sim: float) -> str:
    return "repeat" if sim >= REPEAT_T else "update" if sim >= UPDATE_T else "new"


def score_company(df: pd.DataFrame, emb: np.ndarray, lookback_days: int = LOOKBACK_DAYS) -> list[tuple]:
    """df sorted by published_at (article_id, published_at); emb normalised, same order."""
    t = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    days = ((t - t.min()).dt.total_seconds() / 86400).fillna(-1e9).to_numpy()
    sims = emb @ emb.T
    diff = days[:, None] - days[None, :]                     # i minus j, in days
    earlier = (diff > 0) & (diff <= lookback_days)           # j published before i, within window
    sims = np.where(earlier, sims, -1.0)
    best = sims.argmax(1)
    best_sim = sims[np.arange(len(df)), best]
    ids = df["article_id"].tolist()
    out = []
    for i, aid in enumerate(ids):
        if best_sim[i] < 0:  # nothing earlier in the window
            out.append((aid, 1.0, None, None, "new"))
        else:
            s = float(best_sim[i])
            out.append((aid, round(1 - s, 4), round(s, 4), ids[best[i]], label_for(s)))
    return out


def compute_novelty(conn, embedder, companies: list[dict], log=print) -> dict:
    counts = {"new": 0, "update": 0, "repeat": 0}
    for c in companies:
        df = pd.read_sql("SELECT article_id, title, published_at FROM articles WHERE company_id = ? "
                         "AND is_noise = 0 ORDER BY published_at", conn, params=(c["id"],))
        if df.empty:
            continue
        aliases = c["aliases"] + [c["name"]]
        rows = score_company(df, embedder.encode([strip_company(t, aliases) for t in df.title]))
        conn.execute("DELETE FROM novelty WHERE article_id IN (SELECT article_id FROM articles WHERE company_id = ?)",
                     (c["id"],))
        conn.executemany("INSERT INTO novelty (article_id, novelty_score, max_similarity, nearest_article_id, "
                         "novelty_label) VALUES (?, ?, ?, ?, ?)", rows)
        conn.commit()
        cc = pd.Series([r[4] for r in rows]).value_counts().to_dict()
        for k in counts:
            counts[k] += cc.get(k, 0)
        log(f"  {c['name']}: {cc.get('new', 0)} new, {cc.get('update', 0)} updates, {cc.get('repeat', 0)} repeats")
    return counts
