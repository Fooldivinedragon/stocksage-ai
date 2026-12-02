"""Market impact analysis: does news sentiment line up with what the stock does next?

This is analysis, not a trading system. Everything uses only information available at the time:
features come from news up to the trading day, outcomes are measured on later days, and the
prediction test uses a chronological train/test split.

Outputs:
  - event study: average abnormal returns (AR) and cumulative AR (CAR) around positive and
    negative news days, with t-tests
  - CAR by event type
  - correlation / regression of news features with next-day returns
  - next-day direction prediction vs simple baselines

CLI: .venv\\Scripts\\python.exe -m src.analysis.event_study   (writes reports/evaluation/market_impact.json)
"""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats as st

from src.analysis.returns import align_to_trading_day, daily_returns, market_model_ar
from src.utils.helpers import load_config, project_path

REPORT_PATH = project_path("reports/evaluation/market_impact.json")
POS_T, NEG_T = 0.3, -0.3          # daily net sentiment thresholds for "positive/negative news day"
CAR_WINDOWS = {"CAR[-1,+1]": (-1, 1), "CAR[0,+1]": (0, 1), "CAR[0,+5]": (0, 5),
               "CAR[+1,+5]": (1, 5)}  # +1..+5 starts after the news day: the only 'predictive' window


# ---------------------------------------------------------------- data
def load_inputs(conn):
    cfg = load_config()
    companies = pd.read_sql("SELECT company_id, company_name, ticker FROM companies", conn)
    arts = pd.read_sql(
        """SELECT a.article_id, a.company_id, a.market_date, s.positive_score, s.negative_score,
                  e.event_type, n.novelty_score
           FROM articles a
           JOIN sentiment s ON s.article_id = a.article_id
           LEFT JOIN events e ON e.article_id = a.article_id
           LEFT JOIN novelty n ON n.article_id = a.article_id
           WHERE a.is_noise = 0 AND a.duplicate_of IS NULL AND a.market_date IS NOT NULL""", conn)
    # Headlines that just report a price move ("shares fall 5%") would make the analysis circular:
    # their sentiment is caused by the return we are trying to explain. Leave them out.
    arts = arts[arts.event_type.fillna("") != "stock_movement"]
    arts["net"] = arts.positive_score - arts.negative_score
    prices = pd.read_sql("SELECT ticker, timestamp, close FROM market_prices", conn)
    bench = cfg["prices"].get("benchmark", "^NSEI")
    return companies, arts, prices, bench


def daily_panel(conn) -> pd.DataFrame:
    """One row per company per trading day that had news, with news features and later returns."""
    companies, arts, prices, bench = load_inputs(conn)
    mkt = daily_returns(prices[prices.ticker == bench]) if (prices.ticker == bench).any() else None
    rows = []
    for c in companies.itertuples():
        p = prices[prices.ticker == c.ticker]
        a = arts[arts.company_id == c.company_id].copy()
        if p.empty or a.empty:
            continue
        r = daily_returns(p)
        days = r.index
        a["day"] = align_to_trading_day(a["market_date"], days)
        a = a.dropna(subset=["day"])
        g = a.groupby("day").agg(n_articles=("article_id", "count"), net=("net", "mean"),
                                 pos=("positive_score", "mean"), neg=("negative_score", "mean"),
                                 novelty=("novelty_score", "mean"),
                                 event=("event_type", lambda s: s.mode().iat[0] if s.notna().any() else None))
        pos = {d: i for i, d in enumerate(days)}
        for d, f in g.iterrows():
            i = pos[d]
            row = {"company_id": c.company_id, "company": c.company_name, "ticker": c.ticker, "day": d,
                   **f.to_dict(),
                   "ret_0": r.iloc[i],
                   "ret_prev": r.iloc[i - 1] if i >= 1 else np.nan,
                   "ret_next": r.iloc[i + 1] if i + 1 < len(r) else np.nan}
            if mkt is not None:
                ar = market_model_ar(r, mkt, d, window=(-5, 5))
                if ar is not None:
                    row.update({f"ar_{k}": v for k, v in ar.items()})
            rows.append(row)
    return pd.DataFrame(rows).sort_values("day").reset_index(drop=True)


# ---------------------------------------------------------------- analyses
def _t(x: pd.Series) -> dict:
    x = x.dropna()
    if len(x) < 3:
        return {"n": int(len(x)), "mean": None, "t": None, "p": None}
    t, p = st.ttest_1samp(x, 0.0)
    return {"n": int(len(x)), "mean": float(x.mean()), "t": float(t), "p": float(p)}


def car(df: pd.DataFrame, a: int, b: int) -> pd.Series:
    cols = [f"ar_{k}" for k in range(a, b + 1)]
    return df[cols].sum(axis=1, min_count=len(cols)) if all(c in df for c in cols) else pd.Series(dtype=float)


def event_study(panel: pd.DataFrame) -> dict:
    groups = {"positive news days": panel[panel.net >= POS_T], "negative news days": panel[panel.net <= NEG_T],
              "neutral / mixed days": panel[(panel.net > NEG_T) & (panel.net < POS_T)]}
    out = {}
    for name, g in groups.items():
        path = [float(g[f"ar_{k}"].mean()) if f"ar_{k}" in g and g[f"ar_{k}"].notna().any() else None
                for k in range(-5, 6)]
        cum = list(np.nancumsum([v if v is not None else np.nan for v in path])) if any(path) else []
        out[name] = {"n_days": int(len(g)), "mean_ar_path": path, "mean_car_path": [float(v) for v in cum],
                     "windows": {w: _t(car(g, *ab)) for w, ab in CAR_WINDOWS.items()}}
    pos, neg = car(groups["positive news days"], 0, 1).dropna(), car(groups["negative news days"], 0, 1).dropna()
    if len(pos) >= 3 and len(neg) >= 3:
        t, p = st.ttest_ind(pos, neg, equal_var=False)
        out["positive_minus_negative_CAR[0,+1]"] = {"diff": float(pos.mean() - neg.mean()), "t": float(t), "p": float(p)}
    return out


def by_event_type(panel: pd.DataFrame) -> list[dict]:
    rows = []
    for ev, g in panel.dropna(subset=["event"]).groupby("event"):
        c = car(g, 0, 1)
        rows.append({"event": ev, **_t(c), "abs_car_mean": float(c.abs().mean()) if c.notna().any() else None,
                     "avg_net_sentiment": float(g.net.mean())})
    return sorted(rows, key=lambda r: -r["n"])


def correlations(panel: pd.DataFrame) -> dict:
    out = {}
    for target in ["ret_0", "ret_next", "ar_0", "ar_1"]:
        d = panel[["net", target]].dropna() if target in panel else pd.DataFrame()
        if len(d) >= 10:
            pr, pp = st.pearsonr(d.net, d[target])
            sr, sp = st.spearmanr(d.net, d[target])
            out[target] = {"n": int(len(d)), "pearson_r": float(pr), "pearson_p": float(pp),
                           "spearman_r": float(sr), "spearman_p": float(sp)}
    # OLS: next-day abnormal return ~ net sentiment + log(1 + articles) + same-day return
    cols = ["net", "n_articles", "ret_0"]
    tgt = "ar_1" if "ar_1" in panel else "ret_next"
    d = panel[cols + [tgt]].dropna()
    if len(d) >= 30:
        X = np.column_stack([np.ones(len(d)), d.net, np.log1p(d.n_articles), d.ret_0])
        y = d[tgt].values
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = len(y) - X.shape[1]
        se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (resid @ resid) / dof)
        tv = beta / se
        names = ["intercept", "net_sentiment", "log_articles", "same_day_return"]
        out["regression"] = {"target": tgt, "n": int(len(y)), "r2": float(1 - resid.var() / y.var()),
                             "coefficients": {n: {"coef": float(b), "t": float(t), "p": float(2 * st.t.sf(abs(t), dof))}
                                              for n, b, t in zip(names, beta, tv)}}
    return out


def direction_prediction(panel: pd.DataFrame, train_frac: float = 0.7) -> dict:
    """Predict whether the next trading day is up, using only that day's news features.
    Chronological split: train on the earliest 70% of days, test on the latest 30%."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

    results = {}
    for target, label in [("ret_next", "next-day return"), ("ar_1", "next-day abnormal return")]:
        if target not in panel:
            continue
        d = panel.dropna(subset=["net", "ret_0", target]).copy()
        if len(d) < 80:
            continue
        d["y"] = (d[target] > 0).astype(int)
        d["log_n"] = np.log1p(d.n_articles)
        d["nov"] = d.novelty.fillna(d.novelty.mean() if d.novelty.notna().any() else 0.5)
        cut = d.day.quantile(train_frac)
        tr, te = d[d.day <= cut], d[d.day > cut]
        feats = ["net", "pos", "neg", "log_n", "ret_0", "nov"]
        model = LogisticRegression(max_iter=1000).fit(tr[feats], tr.y)
        prob = model.predict_proba(te[feats])[:, 1]
        pred = (prob >= 0.5).astype(int)
        majority = int(tr.y.mean() >= 0.5)
        baselines = {
            "always majority class (from training data)": np.full(len(te), majority),
            "sentiment sign (up if net > 0)": (te.net > 0).astype(int).values,
            "momentum (same as today's move)": (te.ret_0 > 0).astype(int).values,
        }
        res = {"target": label, "train_days": int(len(tr)), "test_days": int(len(te)),
               "test_period": [str(te.day.min().date()), str(te.day.max().date())],
               "share_up_in_test": float(te.y.mean()),
               "model": {"accuracy": float(accuracy_score(te.y, pred)),
                         "balanced_accuracy": float(balanced_accuracy_score(te.y, pred)),
                         "auc": float(roc_auc_score(te.y, prob)) if te.y.nunique() > 1 else None,
                         "coefficients": dict(zip(feats, map(float, model.coef_[0])))},
               "baselines": {k: {"accuracy": float(accuracy_score(te.y, v)),
                                 "balanced_accuracy": float(balanced_accuracy_score(te.y, v))}
                             for k, v in baselines.items()}}
        results[target] = res
    return results


def run_analysis(conn) -> dict:
    panel = daily_panel(conn)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "news_days": int(len(panel)),
        "companies": int(panel.company_id.nunique()) if len(panel) else 0,
        "period": [str(panel.day.min().date()), str(panel.day.max().date())] if len(panel) else None,
        "thresholds": {"positive": POS_T, "negative": NEG_T},
        "excluded": "headlines classified as stock_movement (they describe the return itself)",
        "event_study": event_study(panel) if len(panel) else {},
        "by_event_type": by_event_type(panel) if len(panel) else [],
        "correlations": correlations(panel) if len(panel) else {},
        "prediction": direction_prediction(panel) if len(panel) else {},
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    from src.database.models import get_connection, init_db

    conn = get_connection()
    init_db(conn)
    rep = run_analysis(conn)
    print(f"news days: {rep['news_days']}  period: {rep['period']}")
    for g, v in rep["event_study"].items():
        if "windows" in v:
            w = v["windows"]["CAR[0,+1]"]
            print(f"  {g:24s} n={v['n_days']:4d}  CAR[0,+1] mean={w['mean']}  p={w['p']}")
    for k, v in rep["prediction"].items():
        print(f"  predict {v['target']}: model acc {v['model']['accuracy']:.3f} (bal {v['model']['balanced_accuracy']:.3f})"
              f"  vs " + ", ".join(f"{b} {m['accuracy']:.3f}" for b, m in v["baselines"].items()))
