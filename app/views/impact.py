"""Market impact view: event study, CAR by event type, correlations, and honest prediction results."""

import json

import plotly.graph_objects as go
import streamlit as st

from app.components import charts, style
from app.components.charts import PLOT_CONFIG
from src.analysis.event_study import REPORT_PATH
from src.nlp.event_classifier import label_name


def pct(v, d=2):
    return "–" if v is None else f"{v * 100:+.{d}f}%"


def pval(p):
    return "–" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def car_chart(es: dict) -> go.Figure:
    fig = go.Figure()
    colours = {"positive news days": charts.POS, "negative news days": charts.NEG, "neutral / mixed days": "#8a8a8a"}
    for name, v in es.items():
        if not isinstance(v, dict) or not v.get("mean_car_path"):
            continue
        fig.add_scatter(x=list(range(-5, 6)), y=[x * 100 for x in v["mean_car_path"]], mode="lines+markers",
                        name=f"{name} (n={v['n_days']})", line=dict(color=colours.get(name, "#ccc"), width=1.6),
                        marker=dict(size=5), hovertemplate="day %{x}: %{y:+.2f}%<extra></extra>")
    fig.add_vline(x=0, line=dict(color="#3a3a3a", dash="dot"))
    fig.add_hline(y=0, line=dict(color="#3a3a3a"))
    fig.update_xaxes(title_text="trading days relative to news day", dtick=1)
    fig.update_yaxes(title_text="cumulative abnormal return %")
    return charts._style(fig, height=340, legend=True)


def render(ctx):
    style.page_head("Does news line up with returns?", "Market impact",
                    ["event study · market model vs NIFTY 50", "analysis, not a trading signal"])
    if not REPORT_PATH.exists():
        style.note("No analysis yet. Run the pipeline (impact stage).")
        return
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    es = rep.get("event_study", {})
    pos, neg = es.get("positive news days", {}), es.get("negative news days", {})
    diff = es.get("positive_minus_negative_CAR[0,+1]", {})
    style.kpis([
        ("News days", f"{rep['news_days']:,}", f"{rep['companies']} companies", ""),
        ("Period", f"{rep['period'][0][:4]}–{rep['period'][1][:4]}" if rep.get("period") else "–",
         f"{rep['period'][0]} to {rep['period'][1]}" if rep.get("period") else "", ""),
        ("Positive days CAR[0,+1]", pct(pos.get("windows", {}).get("CAR[0,+1]", {}).get("mean")),
         f"p = {pval(pos.get('windows', {}).get('CAR[0,+1]', {}).get('p'))}", "up"),
        ("Negative days CAR[0,+1]", pct(neg.get("windows", {}).get("CAR[0,+1]", {}).get("mean")),
         f"p = {pval(neg.get('windows', {}).get('CAR[0,+1]', {}).get('p'))}", "down"),
        ("Difference", pct(diff.get("diff")), f"p = {pval(diff.get('p'))}", ""),
    ])
    style.note(f"A positive news day has average daily net sentiment ≥ {rep['thresholds']['positive']}, a negative "
               f"one ≤ {rep['thresholds']['negative']}. Abnormal return = stock return minus what the market model "
               f"(fitted on the previous ~120 trading days against NIFTY 50) predicts. Excluded: {rep.get('excluded', '')}.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        style.section("Average cumulative abnormal return around news days")
        st.plotly_chart(car_chart(es), width="stretch", theme=None, config=PLOT_CONFIG)
    with right:
        style.section("CAR windows", "mean · t-test p-value")
        rows = ""
        for name in ["positive news days", "negative news days", "neutral / mixed days"]:
            v = es.get(name, {})
            for w, s in v.get("windows", {}).items():
                rows += (f"<tr><td>{name.split()[0]}</td><td>{w}</td><td>{pct(s['mean'])}</td>"
                         f"<td>{pval(s['p'])}</td><td>{s['n']}</td></tr>")
        st.markdown(f'<table class="stat-table"><tr><th>Days</th><th>Window</th><th>Mean</th><th>p</th>'
                    f'<th>n</th></tr>{rows}</table>', unsafe_allow_html=True)
        style.note("Windows that include day 0 measure the reaction on the news day itself. Only CAR[+1,+5] "
                   "starts after the news, so only that one says anything about predictability.")

    # ---------------- prediction
    style.section("Can news predict the next day's direction?", "chronological split: train on earlier 70%, test on later 30%")
    pred = rep.get("prediction", {})
    if not pred:
        style.note("Not enough news days for a prediction test yet.")
    cols = st.columns(len(pred) or 1, gap="large")
    for col, (key, v) in zip(cols, pred.items()):
        with col:
            entries = [("Logistic regression on news features", v["model"]["accuracy"], v["model"]["balanced_accuracy"])]
            entries += [(k, b["accuracy"], b["balanced_accuracy"]) for k, b in v["baselines"].items()]
            best = max(e[2] for e in entries)
            rows = "".join(f'<tr class="{"best" if e[2] == best else ""}"><td>{style.esc(e[0])}</td>'
                           f"<td>{e[1]:.1%}</td><td>{e[2]:.1%}</td></tr>" for e in entries)
            auc = v["model"].get("auc")
            st.markdown(f'<div class="narr-meta" style="margin-bottom:6px">target: {v["target"]} · test '
                        f'{v["test_period"][0]} to {v["test_period"][1]} · {v["test_days"]} days · '
                        f'{v["share_up_in_test"]:.0%} up · AUC {auc:.3f}</div>' if auc else "", unsafe_allow_html=True)
            st.markdown(f'<table class="stat-table"><tr><th>Method</th><th>Accuracy</th><th>Balanced</th></tr>{rows}</table>',
                        unsafe_allow_html=True)
    style.note("Balanced accuracy corrects for more up-days than down-days; 50% is chance. Results near 50% are "
               "expected: prices react to public news fast, mostly on the same day. Reporting this honestly is "
               "part of the result (hypothesis H5).")

    # ---------------- by event type + correlations
    left, right = st.columns(2, gap="large")
    with left:
        style.section("Reaction by event type", "CAR[0,+1] on news days, by main event that day")
        rows = "".join(f"<tr><td>{label_name(r['event'])}</td><td>{r['n']}</td><td>{pct(r['mean'])}</td>"
                       f"<td>{pct(r['abs_car_mean'])}</td><td>{pval(r['p'])}</td></tr>"
                       for r in rep.get("by_event_type", []) if r["n"] >= 3)
        st.markdown(f'<table class="stat-table"><tr><th>Event</th><th>n</th><th>Mean CAR</th><th>Mean |CAR|</th>'
                    f'<th>p</th></tr>{rows}</table>', unsafe_allow_html=True)
        style.note("Mean |CAR| shows how much the stock moves at all after this kind of news, whatever the direction.")
    with right:
        style.section("Correlation of daily net sentiment with returns")
        labels = {"ret_0": "same-day return", "ret_next": "next-day return", "ar_0": "same-day abnormal return",
                  "ar_1": "next-day abnormal return"}
        corr = rep.get("correlations", {})
        rows = "".join(f"<tr><td>{labels[k]}</td><td>{v['n']}</td><td>{v['pearson_r']:+.3f}</td><td>{pval(v['pearson_p'])}</td>"
                       f"<td>{v['spearman_r']:+.3f}</td></tr>" for k, v in corr.items() if k in labels)
        st.markdown(f'<table class="stat-table"><tr><th>Target</th><th>n</th><th>Pearson r</th><th>p</th>'
                    f'<th>Spearman</th></tr>{rows}</table>', unsafe_allow_html=True)
        reg = corr.get("regression")
        if reg:
            rows = "".join(f"<tr><td>{k}</td><td>{c['coef']:+.5f}</td><td>{c['t']:+.2f}</td><td>{pval(c['p'])}</td></tr>"
                           for k, c in reg["coefficients"].items())
            style.section("Regression", f"{reg['target']} · n={reg['n']} · R² {reg['r2']:.3f}")
            st.markdown(f'<table class="stat-table"><tr><th>Term</th><th>Coef</th><th>t</th><th>p</th></tr>{rows}</table>',
                        unsafe_allow_html=True)
