"""Financial event classification.

Three levels, from weakest to strongest:
  1. PrototypeClassifier  - zero-shot baseline: cosine similarity between the headline and a
                            description + examples of each event type (no training data needed)
  2. LLM 'silver' labels  - a hosted LLM labels headlines in batches; used as suggestions in the
                            Label view and as training data until enough human labels exist
  3. TrainedClassifier    - logistic regression on sentence-transformer embeddings, trained on
                            human labels (or silver labels), evaluated on human 'gold' labels

CLI (from the project root):
    .venv\\Scripts\\python.exe -m src.nlp.event_classifier suggest --limit 1500
    .venv\\Scripts\\python.exe -m src.nlp.event_classifier train
    .venv\\Scripts\\python.exe -m src.nlp.event_classifier predict      # label every article
"""

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src.utils.helpers import project_path

# The blueprint's ten classes, plus two that dominate real headlines (analyst calls, price moves),
# which would otherwise all fall into "other".
EVENT_TYPES = {
    "earnings": ("Earnings", "quarterly or annual results, profit, revenue, margins, guidance",
                 ["Infosys Q2 net profit rises 13% to Rs 7,364 crore", "HDFC Bank Q3 results: NII up 9%"]),
    "acquisition": ("Acquisition", "mergers, acquisitions, takeovers, stake purchases, demergers",
                    ["Tata Motors takeover bid for Iveco crosses acceptance threshold",
                     "Reliance to acquire majority stake in retail chain"]),
    "management": ("Management change", "CEO, chairman, director or senior executive appointments and exits",
                   ["HDFC Bank CEO announces surprise exit", "Infosys appoints new CFO"]),
    "regulation": ("Regulation", "RBI, SEBI, government policy, taxes, licences, approvals, compliance",
                   ["RBI imposes restrictions on bank's digital launches", "SEBI tightens F&O rules"]),
    "expansion": ("Expansion", "new plants, capacity, new markets, stores, hiring, large orders or contracts",
                  ["TCS wins $500 million deal from UK insurer", "Tata Motors opens new EV plant"]),
    "litigation": ("Litigation", "lawsuits, court cases, disputes, arbitration, penalties from courts",
                   ["Court rejects Reliance plea in gas dispute", "Bank faces class action lawsuit"]),
    "fraud": ("Fraud or accounting issue", "fraud, accounting irregularities, governance lapses, investigations",
              ["Auditor flags accounting irregularities", "ED probes bank officials in loan fraud"]),
    "product": ("Product launch", "new products, services, models, platforms, AI tools launched",
                ["TCS launches new AI platform for banks", "Tata Motors launches new electric SUV"]),
    "investment": ("Investment", "capital raising, capex plans, investing in startups or technology, buybacks, dividends",
                   ["Reliance to invest Rs 75,000 crore in green energy", "Infosys announces share buyback"]),
    "analyst_rating": ("Analyst view", "brokerage ratings, target prices, upgrades, downgrades, stock picks",
                       ["Goldman Sachs sees 41% upside in Reliance", "Brokerages cut Infosys target price"]),
    "stock_movement": ("Stock movement", "share price rises or falls, rallies, 52-week highs or lows, market moves",
                       ["Infosys shares fall 5% in 5 sessions", "TCS share price surges 28% in October"]),
    "other": ("Other", "anything else: general business news, CSR, awards, events, lists",
              ["Infosys Prize 2026 recognises research in quantum computing", "Stocks to buy this week"]),
}
LABELS = list(EVENT_TYPES)
MODEL_PATH = project_path("models/event_classifier.joblib")
REPORT_PATH = project_path("reports/evaluation/event_classifier.json")


def label_name(key: str) -> str:
    return EVENT_TYPES.get(key, (key,))[0]


# ---------------------------------------------------------------- 1. zero-shot baseline
class PrototypeClassifier:
    name = "prototype-zero-shot"

    def __init__(self, embedder=None):
        from src.nlp.embeddings import Embedder

        self.embedder = embedder or Embedder()
        texts, owners = [], []
        for key, (name, desc, examples) in EVENT_TYPES.items():
            for t in [f"{name}: {desc}"] + examples:
                texts.append(t)
                owners.append(key)
        emb = self.embedder.encode(texts)
        # one prototype vector per class = mean of its description and examples
        self.protos = np.stack([emb[[i for i, o in enumerate(owners) if o == k]].mean(0) for k in LABELS])
        self.protos /= np.linalg.norm(self.protos, axis=1, keepdims=True)

    def predict_proba(self, titles: list[str], emb: np.ndarray | None = None) -> np.ndarray:
        emb = self.embedder.encode(titles) if emb is None else emb
        sims = emb @ self.protos.T
        e = np.exp((sims - sims.max(1, keepdims=True)) * 20)  # temperature-scaled softmax
        return e / e.sum(1, keepdims=True)

    def predict(self, titles, emb=None):
        p = self.predict_proba(titles, emb)
        return [LABELS[i] for i in p.argmax(1)], p.max(1)


# ---------------------------------------------------------------- 2. LLM silver labels
LLM_SYSTEM = (
    "You classify Indian financial news headlines into exactly one event type.\n"
    "Event types:\n" + "\n".join(f"- {k}: {v[1]}" for k, v in EVENT_TYPES.items()) +
    "\nRules: choose the main event the headline reports. If it is mainly about a share price move "
    "with no other event, use stock_movement. Brokerage targets/ratings are analyst_rating. "
    "Reply with JSON only: {\"labels\": {\"<id>\": \"<event_type>\", ...}}"
)


def llm_suggest(items: list[tuple[str, str]], batch_size: int = 40, log=print) -> dict[str, str]:
    """items: (id, headline). Returns id -> event type, using the hosted LLM in batches."""
    from src.utils import llm

    out: dict[str, str] = {}
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        short = {str(i): (aid, title) for i, (aid, title) in enumerate(batch)}
        user = "\n".join(f"{i}: {title}" for i, (_, title) in short.items())
        try:
            reply = llm.parse_json(llm.chat(LLM_SYSTEM, user))
            for i, lab in reply.get("labels", {}).items():
                lab = str(lab).strip().lower()
                if str(i) in short and lab in EVENT_TYPES:
                    out[short[str(i)][0]] = lab
        except Exception as ex:  # noqa: BLE001
            log(f"  ! batch {start // batch_size + 1} failed: {ex}")
        log(f"  suggested {min(start + batch_size, len(items))}/{len(items)}")
    return out


# ---------------------------------------------------------------- 3. trained classifier
class TrainedClassifier:
    def __init__(self, path=MODEL_PATH):
        bundle = joblib.load(path)
        self.model, self.meta = bundle["model"], bundle["meta"]
        self.name = f"logreg-minilm ({self.meta['trained_on']}, n={self.meta['n_train']})"

    def predict(self, titles, emb):
        p = self.model.predict_proba(emb)
        classes = list(self.model.classes_)
        return [classes[i] for i in p.argmax(1)], p.max(1)


def load_best(embedder):
    """Trained model if one exists, otherwise the zero-shot baseline."""
    if MODEL_PATH.exists():
        return TrainedClassifier()
    return PrototypeClassifier(embedder)


def _label_frames(conn):
    gold = pd.read_sql(
        """SELECT l.item_id AS article_id, a.title, l.label, MAX(l.label_id) AS _latest FROM labels l
           JOIN articles a ON a.article_id = l.item_id
           WHERE l.task = 'event' AND l.label != 'skip'
           GROUP BY l.item_id""", conn).drop(columns="_latest")  # latest label per article
    silver = pd.read_sql(
        """SELECT s.item_id AS article_id, a.title, s.label FROM label_suggestions s
           JOIN articles a ON a.article_id = s.item_id WHERE s.task = 'event'""", conn)
    return gold, silver


def train(conn, min_gold: int = 150, log=print) -> dict:
    """Train on human labels if there are enough, otherwise on LLM silver labels.
    Evaluate on human labels where possible, and compare with the zero-shot baseline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split

    from src.nlp.embeddings import Embedder

    gold, silver = _label_frames(conn)
    log(f"labels available: {len(gold)} human, {len(silver)} LLM silver")
    if len(gold) >= min_gold:
        trained_on = "human"
        tr, te = train_test_split(gold, test_size=0.25, random_state=42,
                                  stratify=gold.label if gold.label.value_counts().min() >= 2 else None)
        eval_on = "human (held-out 25%)"
    elif len(silver) >= 100:
        trained_on = "silver"
        tr = silver[~silver.article_id.isin(gold.article_id)]
        if len(gold) >= 30:
            te, eval_on = gold, "human labels"
        else:
            tr, te = train_test_split(tr, test_size=0.2, random_state=42)
            eval_on = "LLM silver (held-out 20%) - no human labels yet"
    else:
        raise RuntimeError("Not enough labels. Run 'suggest' or label headlines in the dashboard first.")

    embedder = Embedder()
    xtr, xte = embedder.encode(tr.title.tolist()), embedder.encode(te.title.tolist())
    model = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
    model.fit(xtr, tr.label)
    pred = model.predict(xte)
    base_pred, _ = PrototypeClassifier(embedder).predict(te.title.tolist(), xte)

    labels_present = sorted(set(te.label) | set(pred))
    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trained_on": trained_on, "evaluated_on": eval_on,
        "n_train": len(tr), "n_test": len(te),
        "model": {"accuracy": accuracy_score(te.label, pred),
                  "macro_f1": f1_score(te.label, pred, average="macro", zero_division=0),
                  "per_class": classification_report(te.label, pred, output_dict=True, zero_division=0)},
        "baseline_zero_shot": {"accuracy": accuracy_score(te.label, base_pred),
                               "macro_f1": f1_score(te.label, base_pred, average="macro", zero_division=0)},
        "confusion": {"labels": labels_present,
                      "matrix": confusion_matrix(te.label, pred, labels=labels_present).tolist()},
        "class_counts_train": tr.label.value_counts().to_dict(),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": {k: report[k] for k in ("trained_at", "trained_on", "n_train")}}, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"model:    accuracy {report['model']['accuracy']:.3f}  macro-F1 {report['model']['macro_f1']:.3f}")
    log(f"baseline: accuracy {report['baseline_zero_shot']['accuracy']:.3f}  "
        f"macro-F1 {report['baseline_zero_shot']['macro_f1']:.3f}   ({eval_on})")
    return report


def classify_articles(conn, embedder=None, only_missing: bool = True, log=print) -> int:
    """Store an event type for every article (or only those without one)."""
    from src.nlp.embeddings import Embedder

    embedder = embedder or Embedder()
    where = "WHERE e.article_id IS NULL" if only_missing else ""
    df = pd.read_sql(f"""SELECT a.article_id, a.title, a.company_id, a.market_date FROM articles a
                         LEFT JOIN events e ON e.article_id = a.article_id {where}""", conn)
    if df.empty:
        return 0
    clf = load_best(embedder)
    log(f"  classifier: {clf.name}")
    labels, conf = clf.predict(df.title.tolist(), embedder.encode(df.title.tolist()))
    conn.executemany(
        """INSERT OR REPLACE INTO events (article_id, event_type, confidence, model_name, company_id,
           event_date, extracted_evidence) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        [(a, lab, float(c), clf.name, cid, md, t) for a, lab, c, cid, md, t in
         zip(df.article_id, labels, conf, df.company_id, df.market_date, df.title)])
    conn.commit()
    return len(df)


if __name__ == "__main__":
    from src.database.models import get_connection, init_db

    p = argparse.ArgumentParser(description="Event classification")
    p.add_argument("command", choices=["suggest", "train", "predict"])
    p.add_argument("--limit", type=int, default=1500, help="headlines to send to the LLM (suggest)")
    a = p.parse_args()
    conn = get_connection()
    init_db(conn)

    if a.command == "suggest":
        todo = pd.read_sql(
            """SELECT a.article_id, a.title FROM articles a
               LEFT JOIN label_suggestions s ON s.item_id = a.article_id AND s.task = 'event'
               WHERE s.item_id IS NULL AND a.is_noise = 0 AND a.duplicate_of IS NULL
               ORDER BY RANDOM() LIMIT ?""", conn, params=(a.limit,))
        from src.utils import llm
        got = llm_suggest(list(zip(todo.article_id, todo.title)))
        conn.executemany("INSERT OR REPLACE INTO label_suggestions (task, item_id, label, source) VALUES "
                         "('event', ?, ?, ?)", [(k, v, llm.model_name()) for k, v in got.items()])
        conn.commit()
        print(f"stored {len(got)} suggestions")
    elif a.command == "train":
        train(conn)
    else:
        print(f"classified {classify_articles(conn, only_missing=False)} articles")
