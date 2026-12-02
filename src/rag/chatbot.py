"""RAG chatbot: retrieve evidence, answer only from it, cite sources, refuse when evidence is missing.

Optional faithfulness check: a second LLM call checks every sentence of the answer against the
cited sources and lists unsupported claims.
"""

import re

from src.rag.retrieval import Retriever
from src.utils import llm

NOT_FOUND = "not found in the available sources"

SYSTEM = f"""You are StockSage, a research assistant for Indian financial news.
Answer ONLY from the numbered sources provided (news headlines and company documents).
- Cite every fact with the source number in square brackets, e.g. [2] or [1][4].
- Mention dates when they matter, and keep numbers exactly as written in the sources.
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}."
- Do not use outside knowledge. Do not give investment advice or price predictions.
- Keep the answer under 120 words."""

CHECK_SYSTEM = """You check an answer against its sources. For each sentence of the answer, decide whether
the cited sources support it. Reply with JSON only:
{"sentences": [{"sentence": "...", "supported": true/false, "reason": "short"}]}"""


def format_sources(hits: list[dict]) -> str:
    lines = []
    for n, h in enumerate(hits, 1):
        meta = ", ".join(x for x in [h["company"], h["date"], h["source"],
                                     f"sentiment {h['sentiment']}" if h["sentiment"] else "",
                                     f"event {h['event']}" if h["event"] else ""] if x)
        lines.append(f"[{n}] ({meta}) {h['text']}")
    return "\n".join(lines)


class Chatbot:
    def __init__(self, retriever: Retriever | None = None):
        self.retriever = retriever or Retriever()

    def answer(self, question: str, k: int = 8, company_ids: list[str] | None = None) -> dict:
        hits = self.retriever.search(question, k=k, company_ids=company_ids)
        if not hits:
            return {"answer": NOT_FOUND + ".", "sources": [], "cited": [], "not_found": True, "model": llm.model_name()}
        reply = llm.normalise_citations(llm.chat(SYSTEM, f"Sources:\n{format_sources(hits)}\n\nQuestion: {question}"))
        cited = sorted({int(c) for c in re.findall(r"\[(\d+)\]", reply) if 1 <= int(c) <= len(hits)})
        return {"answer": reply, "sources": hits, "cited": cited,
                "not_found": NOT_FOUND in reply.lower(), "model": llm.model_name()}

    @staticmethod
    def check_faithfulness(result: dict) -> list[dict]:
        if result["not_found"] or not result["sources"]:
            return []
        msg = f"Sources:\n{format_sources(result['sources'])}\n\nAnswer:\n{result['answer']}"
        try:
            return llm.parse_json(llm.chat(CHECK_SYSTEM, msg)).get("sentences", [])
        except Exception as ex:  # noqa: BLE001
            return [{"sentence": "(check failed)", "supported": None, "reason": str(ex)[:120]}]
