"""Evaluate the RAG chatbot on a question set (data/eval/rag_questions.json).

Each question has:
  question          the text
  answerable        false for questions the sources cannot answer (the bot must refuse)
  expect_in_sources keywords that should appear in the retrieved sources (retrieval recall)
  expect_in_answer  list of keyword groups; each group needs at least one match (answer correctness)

Metrics: retrieval hit rate, answer keyword accuracy, citation validity, refusal accuracy,
and (optional) sentence-level faithfulness from the LLM checker.

CLI: .venv\\Scripts\\python.exe -m src.rag.evaluate [--faithfulness]
The team should extend the question set with questions checked by hand.
"""

import argparse
import json
import time

from src.rag.chatbot import Chatbot
from src.utils.helpers import project_path

QUESTIONS = project_path("data/eval/rag_questions.json")
REPORT = project_path("reports/evaluation/rag.json")


def has_any(text: str, words: list[str]) -> bool:
    t = text.lower()
    return any(w.lower() in t for w in words)


def evaluate(faithfulness: bool = False, pause: float = 3.0) -> dict:
    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    bot = Chatbot()
    rows = []
    for q in qs:
        res = bot.answer(q["question"])
        srcs = " ".join(h["text"] for h in res["sources"])
        row = {"question": q["question"], "answerable": q["answerable"], "answer": res["answer"],
               "refused": res["not_found"], "cited": res["cited"]}
        if q["answerable"]:
            row["retrieval_hit"] = has_any(srcs, q.get("expect_in_sources", [])) if q.get("expect_in_sources") else None
            row["answer_ok"] = all(has_any(res["answer"], g) for g in q.get("expect_in_answer", [])) and not res["not_found"]
            row["citations_ok"] = bool(res["cited"])
        else:
            row["answer_ok"] = res["not_found"]
        if faithfulness and not res["not_found"]:
            checks = bot.check_faithfulness(res)
            row["supported_sentences"] = sum(bool(c.get("supported")) for c in checks)
            row["total_sentences"] = len(checks)
        rows.append(row)
        print(f"{'PASS' if row['answer_ok'] else 'FAIL'}  {q['question']}")
        time.sleep(pause)

    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    hits = [r["retrieval_hit"] for r in ans if r.get("retrieval_hit") is not None]
    summary = {
        "questions": len(rows),
        "retrieval_hit_rate": sum(hits) / len(hits) if hits else None,
        "answer_accuracy": sum(r["answer_ok"] for r in ans) / len(ans) if ans else None,
        "citation_rate": sum(r["citations_ok"] for r in ans) / len(ans) if ans else None,
        "refusal_accuracy": sum(r["answer_ok"] for r in un) / len(un) if un else None,
    }
    if faithfulness:
        tot = sum(r.get("total_sentences", 0) for r in rows)
        summary["faithfulness"] = sum(r.get("supported_sentences", 0) for r in rows) / tot if tot else None
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--faithfulness", action="store_true", help="also run the sentence-level LLM check")
    evaluate(faithfulness=p.parse_args().faithfulness)
