# StockSage AI

An explainable financial news intelligence system: transformer-based NLP on Indian financial
news, narrative and novelty detection, a cited RAG chatbot, and event-driven market impact analysis.

> Sentiment describes the tone of news. Nothing here is a price forecast or investment advice.

## Quick start (Windows PowerShell, from this folder)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m spacy download en_core_web_sm
copy .env.example .env        # then paste a free Groq or Gemini key into .env

.venv\Scripts\python.exe -m src.data.backfill     # 3 years of headlines + full processing (~40 min)
.venv\Scripts\streamlit.exe run app/main.py       # dashboard
.venv\Scripts\python.exe -m pytest tests -q       # tests
```

Daily refresh: `python -m src.pipeline`, or the **Run pipeline** button in the dashboard's Pipeline view.

## Data

| Data | Source | Notes |
|---|---|---|
| Headlines (live) | Google News RSS, 3 queries per company | `src/data/collect_news.py` |
| Headlines (history) | Google News with `after:/before:` month by month, 36 months | `src/data/backfill.py`, resumable, progress in `backfill_log` |
| Prices | yfinance, 5 years daily + NIFTY 50 (`^NSEI`) as the market benchmark | `src/data/collect_prices.py` |
| Company documents | PDFs you add to `data/documents/<COMPANY_ID>/` (results press releases, annual reports) | used by the chatbot |
| Event labels (gold) | the team, in the dashboard's Label view | AI suggestions shown, humans decide |
| Extra datasets | any news CSV, e.g. from Kaggle: `python -m src.pipeline --csv data\raw\file.csv` | columns are guessed |
| Evaluation | Financial PhraseBank (sentiment), `poc_test.py` | |

## Pipeline (11 stages, `src/pipeline.py`)

| Stage | Module | Method |
|---|---|---|
| collect | `src/data/collect_news.py` | Google News RSS |
| clean | `src/data/preprocess.py` | strip sources, flag price pages, IST market-day alignment, exact-duplicate hash |
| deduplicate | `src/data/preprocess.py` | MiniLM cosine ≥ 0.85 within 3 days, unless the headlines' numbers conflict |
| sentiment | `src/nlp/sentiment.py` | FinBERT (ProsusAI/finbert), all 3 probabilities stored |
| entities | `src/nlp/ner.py` | spaCy + alias list → canonical company id |
| events | `src/nlp/event_classifier.py` | 12 event types; zero-shot prototype baseline → logistic regression on MiniLM embeddings trained on LLM silver labels, then human gold labels |
| novelty | `src/nlp/novelty.py` | 1 − max similarity with earlier same-company news (30 days, company names removed): new / update / repeat |
| narratives | `src/nlp/clustering.py`, `src/nlp/summarizer.py` | agglomerative clustering on cosine distance + time penalty, class-based TF-IDF keywords, LLM title + summary with number check |
| prices | `src/data/collect_prices.py` | yfinance with retries |
| index | `src/rag/ingestion.py` | FAISS over headlines + PDF chunks (220 words, 40 overlap) |
| impact | `src/analysis/event_study.py` | market-model abnormal returns, CAR windows, t-tests, correlation, OLS, next-day direction vs baselines (chronological split) |

Every run is logged in `pipeline_runs` and visible in the dashboard.

## Dashboard views

Overview · News (sentiment, event, novelty per headline) · Narratives (timeline + summaries) ·
Impact (event study, prediction vs baselines) · Ask (RAG chatbot with citations and optional
sentence-level faithfulness check) · Compare · Label (gold labels, inter-annotator kappa) ·
Pipeline (run, backfill, retrain, live log) · Data (inventory + per-article processing trace)

## Evaluation outputs

- `reports/evaluation/event_classifier.json`: macro-F1, per-class report, confusion matrix, zero-shot baseline
- `reports/evaluation/market_impact.json`: event study, CAR by event type, correlations, prediction vs baselines
- `results/`: proof-of-concept tests (FinBERT 92.7% vs VADER 55.3% on Financial PhraseBank)

## Team

| Member | GitHub | Role |
|---|---|---|
| Akshat Sharma | [@Fooldivinedragon](https://github.com/Fooldivinedragon) | Data engineering, pipeline and dashboard |
| [Member 2] | | Core NLP: sentiment, entities, event classification |
| [Member 3] | [@Ansh683](https://github.com/Ansh683) | Advanced NLP: novelty, narratives, summaries |
| [Member 4] | | RAG chatbot and market impact analysis |

## Team workflow

1. Everyone labels in the **Label** view under their own name (same headlines first → agreement/kappa).
2. After ~150+ human labels: **Pipeline → Retrain event classifier**. It then trains on human labels and
   reports macro-F1 on a held-out 25%.
3. Add company PDFs to `data/documents/<ID>/` and re-run the pipeline to include them in the chatbot.

## Known limitations

- Headlines only for news (no article bodies); full text comes from company PDFs you add.
- Google News rate-limits heavy use; the backfill pauses and can retry empty months.
- Event classifier is trained on LLM silver labels until the team's gold labels exist.
- Alias matching: "reliance" can also match Reliance Power / Infra. Exchange holidays are handled by
  moving to the next trading day in the price data.
- Market impact: news-day returns are largely same-day reactions; headlines that only describe a price
  move are excluded to avoid circularity.
