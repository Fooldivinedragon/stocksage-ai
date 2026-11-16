"""
StockSage AI - Proof-of-concept tests (1-5).

Checks whether the core models give useful results before building the full project.
  1. FinBERT vs VADER accuracy on Financial PhraseBank
  2. FinBERT on live Google News headlines
  3. spaCy NER: does it find the company names?
  4. Duplicate detection with sentence embeddings
  5. Stock prices from yfinance

Run:  .venv\\Scripts\\python.exe poc_test.py
Results are saved in the results/ folder.
"""

import random
import re
import time
import urllib.parse
import zipfile
from pathlib import Path

import feedparser
import pandas as pd

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

COMPANIES = {
    "Reliance Industries": "RELIANCE.NS",
    "Tata Motors": "TMPV.NS",  # passenger vehicles; old TATAMOTORS.NS no longer exists after the demerger
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "TCS": "TCS.NS",
}

summary = []  # (test, result, verdict)


def header(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ---------------------------------------------------------------- shared models
def load_finbert():
    from transformers import pipeline

    return pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True)


def finbert_predict(clf, texts, batch_size=32):
    """Return (label, {label: prob}) for each text."""
    out = []
    for scores in clf(texts, batch_size=batch_size):
        probs = {s["label"].lower(): s["score"] for s in scores}
        out.append((max(probs, key=probs.get), probs))
    return out


# ---------------------------------------------------------------- test 1
def load_phrasebank(n=300, seed=42):
    """Download Financial PhraseBank (75% annotator agreement) and sample n sentences."""
    from huggingface_hub import hf_hub_download

    zip_path = hf_hub_download(
        repo_id="takala/financial_phrasebank",
        filename="data/FinancialPhraseBank-v1.0.zip",
        repo_type="dataset",
    )
    with zipfile.ZipFile(zip_path) as z:
        name = next(f for f in z.namelist() if f.endswith("Sentences_75Agree.txt"))
        raw = z.read(name).decode("latin-1")
    rows = []
    for line in raw.splitlines():
        if "@" in line:
            text, label = line.rsplit("@", 1)
            rows.append((text.strip(), label.strip()))
    random.Random(seed).shuffle(rows)
    return pd.DataFrame(rows[:n], columns=["text", "label"])


def test1(finbert):
    header("TEST 1: FinBERT vs VADER on Financial PhraseBank")
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    df = load_phrasebank()
    print(f"Loaded {len(df)} sentences. Label counts: {df.label.value_counts().to_dict()}")

    t = time.time()
    df["finbert"] = [lab for lab, _ in finbert_predict(finbert, df.text.tolist())]
    print(f"FinBERT took {time.time() - t:.1f}s on CPU")

    vader = SentimentIntensityAnalyzer()

    def vader_label(text):
        c = vader.polarity_scores(text)["compound"]
        return "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"

    df["vader"] = df.text.apply(vader_label)

    for model in ["finbert", "vader"]:
        acc = accuracy_score(df.label, df[model])
        f1 = f1_score(df.label, df[model], average="macro")
        print(f"\n{model.upper()}: accuracy={acc:.3f}  macro-F1={f1:.3f}")
        print(classification_report(df.label, df[model], digits=3, zero_division=0))
        summary.append((f"1. {model} on PhraseBank", f"acc {acc:.1%}, macro-F1 {f1:.3f}", ""))

    df.to_csv(RESULTS / "test1_phrasebank.csv", index=False)
    fb = f1_score(df.label, df.finbert, average="macro")
    vd = f1_score(df.label, df.vader, average="macro")
    summary[-2] = (*summary[-2][:2], "PASS" if fb >= 0.80 and fb > vd else "CHECK")
    summary[-1] = (*summary[-1][:2], "baseline")


# ---------------------------------------------------------------- test 2
def fetch_headlines(per_company=8):
    rows = []
    for company, ticker in COMPANIES.items():
        q = urllib.parse.quote(f'"{company}" share')
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        feed = feedparser.parse(url)
        for e in feed.entries[:per_company]:
            title = re.sub(r"\s+-\s+[^-]+$", "", e.title).strip()  # drop " - Source"
            rows.append({
                "company": company,
                "ticker": ticker,
                "title": title,
                "source": e.get("source", {}).get("title", ""),
                "published": e.get("published", ""),
                "url": e.link,
            })
    return pd.DataFrame(rows)


def test2(finbert):
    header("TEST 2: FinBERT on live Google News headlines")
    news = fetch_headlines()
    if news.empty:
        print("No headlines fetched (network or RSS problem).")
        summary.append(("2. Live news + FinBERT", "no headlines fetched", "FAIL"))
        return news
    preds = finbert_predict(finbert, news.title.tolist())
    news["sentiment"] = [lab for lab, _ in preds]
    news["confidence"] = [round(max(p.values()), 3) for _, p in preds]
    news.to_csv(RESULTS / "test2_live_news.csv", index=False)

    pd.set_option("display.width", 200, "display.max_colwidth", 95)
    print(news[["company", "sentiment", "confidence", "title"]].to_string(index=False))
    dist = news.sentiment.value_counts().to_dict()
    print(f"\nFetched {len(news)} headlines. Sentiment counts: {dist}")
    summary.append(("2. Live news + FinBERT", f"{len(news)} headlines, {dist}", "REVIEW BY EYE"))
    return news


# ---------------------------------------------------------------- test 3
ALIASES = {
    "Reliance Industries": ["reliance", "ril"],
    "Tata Motors": ["tata motors", "tata motor", "tmpv", "tmcv", "tamo"],
    "Infosys": ["infosys", "infy"],
    "HDFC Bank": ["hdfc bank", "hdfc"],
    "TCS": ["tcs", "tata consultancy"],
}


def test3(news):
    header("TEST 3: spaCy NER - does it find the company?")
    if news.empty:
        summary.append(("3. spaCy NER", "skipped (no headlines)", "SKIP"))
        return
    import spacy

    nlp = spacy.load("en_core_web_sm")
    found_spacy, found_alias, rows = 0, 0, []
    for _, r in news.iterrows():
        doc = nlp(r.title)
        orgs = [e.text for e in doc.ents if e.label_ == "ORG"]
        aliases = ALIASES[r.company]
        hit_spacy = any(a in o.lower() for o in orgs for a in aliases)
        hit_alias = any(re.search(rf"\b{re.escape(a)}\b", r.title.lower()) for a in aliases)
        found_spacy += hit_spacy
        found_alias += hit_alias
        rows.append({
            "company": r.company,
            "title": r.title,
            "spacy_orgs": "; ".join(orgs),
            "spacy_found": hit_spacy,
            "alias_found": hit_alias,
            "all_entities": "; ".join(f"{e.text}[{e.label_}]" for e in doc.ents),
        })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "test3_ner.csv", index=False)

    n = len(out)
    print(out[["company", "spacy_found", "alias_found", "spacy_orgs"]].head(15).to_string(index=False))
    print(f"\nspaCy found the target company in {found_spacy}/{n} headlines ({found_spacy / n:.0%})")
    print(f"Alias list found it in            {found_alias}/{n} headlines ({found_alias / n:.0%})")
    summary.append(("3. spaCy NER alone", f"{found_spacy}/{n} ({found_spacy / n:.0%})",
                    "PASS" if found_spacy / n >= 0.8 else "WEAK"))
    summary.append(("3. spaCy + alias list", f"{found_alias}/{n} ({found_alias / n:.0%})",
                    "PASS" if found_alias / n >= 0.8 else "WEAK"))


# ---------------------------------------------------------------- test 4
PAIRS = [  # (a, b, should_be_duplicate)
    ("Infosys Q2 net profit rises 13% to Rs 7,364 crore",
     "Infosys reports 13% jump in second-quarter profit at Rs 7,364 crore", True),
    ("Reliance Industries shares hit record high after Jio IPO announcement",
     "RIL stock jumps to all-time high as company confirms Jio listing", True),
    ("Tata Motors recalls 10,000 EVs over battery fault",
     "Tata Motors issues recall of electric vehicles due to battery defect", True),
    ("HDFC Bank raises fixed deposit rates by 25 basis points",
     "HDFC Bank hikes FD interest rates by 0.25%", True),
    ("Infosys Q2 net profit rises 13% to Rs 7,364 crore",
     "Infosys announces new AI partnership with Microsoft", False),
    ("Reliance Industries shares hit record high after Jio IPO announcement",
     "Reliance shares fall 3% on weak refining margins", False),
    ("Tata Motors recalls 10,000 EVs over battery fault",
     "TCS wins $500 million deal from UK insurer", False),
    ("HDFC Bank raises fixed deposit rates by 25 basis points",
     "HDFC Bank CEO to step down next year", False),
]


def test4(news):
    header("TEST 4: Duplicate detection with sentence embeddings")
    from sentence_transformers import SentenceTransformer, util

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # 4a: hand-made pairs with known answers
    a = model.encode([p[0] for p in PAIRS], convert_to_tensor=True)
    b = model.encode([p[1] for p in PAIRS], convert_to_tensor=True)
    sims = util.cos_sim(a, b).diagonal().tolist()
    rows = [{"a": p[0], "b": p[1], "is_duplicate": p[2], "similarity": round(s, 3)}
            for p, s in zip(PAIRS, sims)]
    pairs = pd.DataFrame(rows)
    print(pairs[["is_duplicate", "similarity", "a", "b"]].to_string(index=False))

    best = max(((t, sum((s >= t) == d for s, d in zip(sims, pairs.is_duplicate)))
                for t in [x / 100 for x in range(50, 96, 5)]), key=lambda x: x[1])
    dup_mean = pairs[pairs.is_duplicate].similarity.mean()
    diff_mean = pairs[~pairs.is_duplicate].similarity.mean()
    print(f"\nAverage similarity: duplicates={dup_mean:.3f}, different stories={diff_mean:.3f}")
    print(f"Best threshold {best[0]:.2f} classifies {best[1]}/{len(PAIRS)} pairs correctly")
    summary.append(("4. Duplicate pairs", f"dup {dup_mean:.2f} vs diff {diff_mean:.2f}; "
                    f"{best[1]}/{len(PAIRS)} correct @ {best[0]:.2f}",
                    "PASS" if best[1] >= len(PAIRS) - 1 else "WEAK"))

    # 4b: most similar real headline pairs
    if not news.empty:
        emb = model.encode(news.title.tolist(), convert_to_tensor=True)
        sim = util.cos_sim(emb, emb)
        top = []
        for i in range(len(news)):
            for j in range(i + 1, len(news)):
                top.append((sim[i][j].item(), news.title[i], news.title[j]))
        top.sort(reverse=True)
        print("\nMost similar real headline pairs (possible duplicates):")
        for s, x, y in top[:6]:
            print(f"  {s:.3f} | {x}\n        | {y}")
        pd.DataFrame(top[:30], columns=["similarity", "a", "b"]).to_csv(
            RESULTS / "test4_live_similar_pairs.csv", index=False)
    pairs.to_csv(RESULTS / "test4_pairs.csv", index=False)


# ---------------------------------------------------------------- test 5
def test5():
    header("TEST 5: Stock prices from yfinance")
    import yfinance as yf

    ok = 0
    for company, ticker in COMPANIES.items():
        try:
            df = yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True)
            if df.empty:
                print(f"{ticker:15s} NO DATA")
                continue
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
            missing = int(df[["Open", "High", "Low", "Close", "Volume"]].isna().sum().sum())
            print(f"{ticker:15s} {len(df):4d} days  {df.index[0].date()} -> {df.index[-1].date()}  "
                  f"last close {df.Close.iloc[-1]:,.2f}  missing values: {missing}")
            df.to_csv(RESULTS / f"test5_{ticker}.csv")
            ok += 1
        except Exception as ex:  # noqa: BLE001
            print(f"{ticker:15s} ERROR: {ex}")
    summary.append(("5. yfinance prices", f"{ok}/{len(COMPANIES)} tickers OK",
                    "PASS" if ok == len(COMPANIES) else "CHECK"))


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    print("Loading FinBERT...")
    finbert = load_finbert()
    test1(finbert)
    news = test2(finbert)
    test3(news)
    test4(news)
    test5()

    header("SUMMARY")
    s = pd.DataFrame(summary, columns=["test", "result", "verdict"])
    print(s.to_string(index=False))
    s.to_csv(RESULTS / "summary.csv", index=False)
    print(f"\nAll results saved in {RESULTS}")
