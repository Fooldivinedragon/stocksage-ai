# StockSage AI

An explainable financial news intelligence system: transformer-based NLP on Indian
financial news, linked to stock-market data.

**Current stage: MVP.** News collection → cleaning → deduplication → FinBERT sentiment →
entity extraction → SQLite → Streamlit dashboard with price charts.

> Sentiment describes the tone of news. It is not a stock-price prediction or investment advice.

## Quick start (Windows PowerShell)

```powershell
cd stocksage-ai
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m spacy download en_core_web_sm

# 1. collect news + prices and run the NLP pipeline (about 2 minutes)
.venv\Scripts\python.exe -m src.pipeline

# 2. open the dashboard
.venv\Scripts\streamlit.exe run app/main.py

# 3. run the tests
.venv\Scripts\python.exe -m pytest tests -q
```

Run the pipeline again any time to add new articles. Existing results are kept.
To add a dataset (e.g. from Kaggle): `python -m src.pipeline --csv data\raw\news.csv`
(it guesses the title/date/source columns and detects companies from the headline).

## What the pipeline does

| Step | Module | Notes |
|---|---|---|
| Collect news | `src/data/collect_news.py` | Google News RSS (3 queries per company), or a CSV dataset |
| Clean | `src/data/preprocess.py` | strips " - Source", flags price pages as noise, parses timestamps to UTC |
| Market date | `src/data/preprocess.py` | news after 15:30 IST or at weekends counts for the next trading day |
| Exact duplicates | `src/data/preprocess.py` | same company + same normalised title |
| Near-duplicates | `src/data/preprocess.py`, `src/nlp/embeddings.py` | MiniLM cosine ≥ 0.85 within 3 days, unless the headlines' numbers conflict |
| Sentiment | `src/nlp/sentiment.py` | FinBERT; stores all 3 probabilities |
| Entities | `src/nlp/ner.py` | spaCy entities + alias list → canonical company id |
| Prices | `src/data/collect_prices.py` | yfinance, 1 year daily, with retries |
| Storage | `src/database/` | SQLite at `data/stocksage.db` |

All settings (companies, tickers, aliases, queries, thresholds, noise patterns) are in
`config/config.yaml`.

## Dashboard

- **Overview:** sentiment distribution, weekly sentiment, price chart with news days coloured by sentiment
- **News feed:** every headline with FinBERT's three probabilities (why it chose the label), entities and source link
- **Compare companies:** average net sentiment and price change across companies

## Known limitations (MVP)

- Google News RSS gives headlines only (no article body) and up to ~100 items per query.
- FinBERT misreads some price-movement headlines ("rallies 3%" → negative). Proof-of-concept accuracy: 92.7% on Financial PhraseBank, ~88% on live headlines.
- Alias matching: "reliance" can also match Reliance Power / Reliance Infra.
- Exchange holidays aren't handled in market-date alignment yet.
- Tata Motors uses the post-demerger ticker `TMPV.NS` (passenger vehicles).

## Proof-of-concept tests

`poc_test.py` (tests 1–5) and `test6_rag.py` (RAG chatbot, needs a free Groq/Gemini key in `.env`)
were run before the MVP to check the models are good enough. Results are in `results/`.

## Next phases

Event classification → narrative clustering → novelty detection → summarisation → RAG chatbot →
market impact analysis → evaluation.
