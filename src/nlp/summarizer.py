"""Narrative titles and summaries.

  - extractive baseline: the headlines closest to the narrative's centre (always available)
  - abstractive: an LLM writes a title and 2-3 sentence summary from the narrative's headlines,
    with source numbers; one request per company keeps within free-tier limits
  - factual check: every number in a summary must appear in its source headlines, otherwise
    it is flagged (generic summarisers are known to invent or change numbers)
"""

import json

from src.utils import llm
from src.utils.helpers import extract_numbers

MAX_PER_COMPANY = 16     # largest narratives per company that get an LLM summary
HEADLINES_PER = 8
BATCH = 4                # narratives per LLM request

SYSTEM = """You write titles and summaries of financial news narratives, using ONLY the given headlines.
For each narrative: a title of at most 8 words, and a summary of 2-3 sentences that keeps numbers
exactly as written and cites headline numbers like [1][3]. No outside knowledge, no advice.
Reply with JSON only: {"narratives": {"<id>": {"title": "...", "summary": "..."}}}"""


def numbers_not_in_sources(summary: str, sources: list[str]) -> list[str]:
    src = set().union(*(extract_numbers(s) for s in sources)) if sources else set()
    import re
    clean = re.sub(r"\[\d+\]", "", summary)  # citation markers are not claims
    return sorted(n for n in extract_numbers(clean) if n not in src)


def extractive(n: dict, k: int = 2) -> str:
    return " / ".join(n["headlines"][:k])


def summarise(conn, narratives: list[dict], log=print) -> dict:
    stats = {"llm": 0, "extractive": 0, "numbers_flagged": 0}
    by_company: dict[str, list[dict]] = {}
    for n in narratives:
        by_company.setdefault(n["company_id"], []).append(n)

    for cid, items in by_company.items():
        top = sorted(items, key=lambda n: -n["n_articles"])[:MAX_PER_COMPANY]
        results = {}
        if llm.available():
            for start in range(0, len(top), BATCH):  # small batches: long JSON replies get cut off
                batch = top[start:start + BATCH]
                user = "\n\n".join(f"Narrative {n['narrative_id']}:\n" +
                                   "\n".join(f"[{i}] {h}" for i, h in enumerate(n["headlines"][:HEADLINES_PER], 1))
                                   for n in batch)
                for attempt in range(2):
                    try:
                        results.update(llm.parse_json(llm.chat(SYSTEM, user)).get("narratives", {}))
                        break
                    except Exception as ex:  # noqa: BLE001
                        if attempt:
                            log(f"  ! {cid}: LLM summary batch failed ({str(ex)[:80]}); extractive used")
        for n in items:
            r = results.get(n["narrative_id"]) or {}
            srcs = n["headlines"][:HEADLINES_PER]
            if r.get("summary"):
                summary, title, model = llm.normalise_citations(r["summary"]), r.get("title") or n["topic_name"], llm.model_name()
                flagged = numbers_not_in_sources(summary, srcs)
                stats["llm"] += 1
                stats["numbers_flagged"] += bool(flagged)
            else:
                summary, title, model, flagged = extractive(n), n["topic_name"], "extractive-centroid", []
                stats["extractive"] += 1
            conn.execute("UPDATE narratives SET topic_name = ?, description = ?, updated_at = datetime('now') "
                         "WHERE narrative_id = ?", (title, summary, n["narrative_id"]))
            conn.execute("INSERT OR REPLACE INTO summaries (target_type, target_id, summary, summary_model, sources, "
                         "numbers_check) VALUES ('narrative', ?, ?, ?, ?, ?)",
                         (n["narrative_id"], summary, model, json.dumps(srcs), ", ".join(flagged)))
        conn.commit()
        log(f"  {cid}: {len(results)} LLM summaries, {len(items) - len(results)} extractive")
    return stats
