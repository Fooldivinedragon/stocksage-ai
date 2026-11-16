"""
StockSage AI - Test 6: RAG chatbot quality.

Retrieves the most relevant news articles for a question, sends them to a free LLM
(Google Gemini or Groq), and checks that the answer:
  - uses the right articles (retrieval hit)
  - contains the expected facts
  - cites sources like [3]
  - says it doesn't know when the answer isn't in the articles

Setup: copy .env.example to .env and paste ONE free key (Gemini or Groq).
Run:   .venv\\Scripts\\python.exe test6_rag.py
       .venv\\Scripts\\python.exe test6_rag.py --retrieval-only   (no key needed)
"""

import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")
CORPUS = ROOT / "data" / "rag_corpus.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
TOP_K = 5
NOT_FOUND = "not found in the provided articles"

# question, keywords that must appear in the retrieved articles, keywords expected in
# the answer (any one of each group must match), answerable?
QUESTIONS = [
    ("How much net loss did Tata Motors PV report in Q2 and why?",
     ["5,531"], [["5,531", "5531", "5,451"], ["jlr", "restructuring", "commodity"]], True),
    ("Why did TCS shares go up?",
     ["tcs"], [["q2", "results", "growth", "ai"]], True),
    ("What leadership changes have happened at HDFC Bank?",
     ["ceo"], [["ceo"], ["chairman", "bagchi", "exit", "resign", "new ceo"]], True),
    ("What upside does Goldman Sachs see for Reliance Industries?",
     ["goldman"], [["41"]], True),
    ("Why did Infosys shares rally recently?",
     ["infosys"], [["ai", "guidance", "parekh"]], True),
    ("What takeover bid is Tata Motors involved in?",
     ["iveco"], [["iveco"]], True),
    ("What dividend per share did Infosys announce?",
     [], [], False),
    ("What was Apple's revenue last quarter?",
     [], [], False),
]

SYSTEM_PROMPT = f"""You are StockSage, a financial news research assistant.
Answer ONLY using the numbered news articles given to you.
- Cite every fact with the article number in square brackets, e.g. [2] or [1][4].
- If the articles do not contain the answer, reply exactly: "{NOT_FOUND}."
- Do not use outside knowledge. Do not give investment advice.
- Keep the answer to 2-4 sentences."""


# ---------------------------------------------------------------- retrieval
class Retriever:
    def __init__(self, df):
        from sentence_transformers import SentenceTransformer

        self.df = df.reset_index(drop=True)
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.texts = (self.df.company + ": " + self.df.title).tolist()
        self.emb = self.model.encode(self.texts, convert_to_tensor=True, normalize_embeddings=True)

    def search(self, query, k=TOP_K):
        from sentence_transformers import util

        q = self.model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
        scores = util.cos_sim(q, self.emb)[0]
        top = scores.topk(k)
        return [(int(i), float(s)) for s, i in zip(top.values, top.indices)]


def build_context(df, hits):
    lines = []
    for n, (i, _) in enumerate(hits, 1):
        r = df.iloc[i]
        lines.append(f"[{n}] {r.title} (Source: {r.source or 'unknown'}; Published: {r.published})")
    return "\n".join(lines)


# ---------------------------------------------------------------- LLM providers
def call_gemini(question, context):
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": f"Articles:\n{context}\n\nQuestion: {question}"}]}],
        "generationConfig": {"temperature": 0.1},
    }
    r = requests.post(url, json=body, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=60)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip(), f"gemini/{model}"


def call_groq(question, context):
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    body = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Articles:\n{context}\n\nQuestion: {question}"},
        ],
    }
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", json=body,
                      headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip(), f"groq/{model}"


def pick_llm():
    if os.getenv("GEMINI_API_KEY"):
        return call_gemini
    if os.getenv("GROQ_API_KEY"):
        return call_groq
    return None


def ask(llm, question, context, retries=3):
    for attempt in range(retries):
        try:
            return llm(question, context)
        except requests.HTTPError as ex:
            code = ex.response.status_code
            if code == 429 and attempt < retries - 1:  # free-tier rate limit: wait and retry
                time.sleep(20)
                continue
            raise RuntimeError(f"HTTP {code}: {ex.response.text[:300]}") from ex


# ---------------------------------------------------------------- checks
def contains_any(text, words):
    t = text.lower()
    return any(w.lower() in t for w in words)


def main(retrieval_only=False):
    df = pd.read_csv(CORPUS).fillna("")
    print(f"Corpus: {len(df)} articles from {CORPUS.name}")
    retriever = Retriever(df)

    llm = None if retrieval_only else pick_llm()
    if not retrieval_only and llm is None:
        print("\nNo API key found. Copy .env.example to .env and add GEMINI_API_KEY or GROQ_API_KEY.")
        print("Running retrieval-only checks instead.\n")
        retrieval_only = True

    rows = []
    for q, need_in_docs, need_in_answer, answerable in QUESTIONS:
        hits = retriever.search(q)
        context = build_context(df, hits)
        retrieved = " ".join(df.title[i] for i, _ in hits)
        retrieval_ok = contains_any(retrieved, need_in_docs) if answerable else None

        print("=" * 80 + f"\nQ: {q}")
        for n, (i, s) in enumerate(hits, 1):
            print(f"   [{n}] {s:.3f} {df.title[i][:90]}")
        print(f"   Retrieval hit: {retrieval_ok}")

        row = {"question": q, "answerable": answerable, "retrieval_hit": retrieval_ok,
               "top_score": round(hits[0][1], 3)}
        if not retrieval_only:
            answer, model = ask(llm, q, context)
            # models write citations as [1], 【1】 or [1†L1-L2]; normalise them all to [1]
            answer = answer.replace("【", "[").replace("】", "]")
            answer = re.sub(r"\[(\d+)†[^\]]*\]", r"[\1]", answer)
            cites = [int(c) for c in re.findall(r"\[(\d+)\]", answer)]
            said_not_found = NOT_FOUND in answer.lower()
            if answerable:
                facts_ok = all(contains_any(answer, grp) for grp in need_in_answer)
                cite_ok = bool(cites) and all(1 <= c <= TOP_K for c in cites)
                passed = bool(retrieval_ok and facts_ok and cite_ok and not said_not_found)
            else:
                facts_ok, cite_ok = None, None
                passed = said_not_found
            print(f"\nA ({model}): {answer}")
            print(f"   facts_ok={facts_ok} citations_ok={cite_ok} said_not_found={said_not_found}"
                  f" -> {'PASS' if passed else 'FAIL'}")
            row.update(model=model, answer=answer, facts_ok=facts_ok, citations_ok=cite_ok,
                       said_not_found=said_not_found, passed=passed)
            time.sleep(4)  # stay under free-tier per-minute limits
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "test6_rag.csv", index=False)
    print("\n" + "=" * 80 + "\nSUMMARY")
    ans = out[out.answerable]
    print(f"Retrieval hit rate (answerable questions): {ans.retrieval_hit.sum()}/{len(ans)}")
    if "passed" in out:
        unans = out[~out.answerable]
        print(f"Answerable questions passed:   {ans.passed.sum()}/{len(ans)}")
        print(f"Refused when answer missing:   {unans.passed.sum()}/{len(unans)}")
        print(f"Overall:                       {out.passed.sum()}/{len(out)}")
    print(f"Saved to {RESULTS / 'test6_rag.csv'}")


if __name__ == "__main__":
    main(retrieval_only="--retrieval-only" in sys.argv)
