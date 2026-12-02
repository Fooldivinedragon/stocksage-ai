"""All companies side by side."""

import pandas as pd
import streamlit as st

from app.components import charts, style
from app.components.charts import PLOT_CONFIG


def render(ctx):
    allf = ctx.filtered()
    style.page_head("All companies", "Compare", [ctx.range_text(), f"{len(allf)} articles after filters"])

    rows = []
    for cid, g in allf.groupby("company_id"):
        c = ctx.company(cid)
        p = ctx.prices_in_range(c["ticker"])
        change = (p["close"].iloc[-1] / p["close"].iloc[0] - 1) if len(p) >= 2 else None
        vc = g["predicted_label"].value_counts(normalize=True)
        rows.append({"Company": c["company_name"], "Ticker": c["ticker"], "Articles": len(g),
                     "Positive %": vc.get("positive", 0), "Negative %": vc.get("negative", 0),
                     "Avg net sentiment": g["net_sentiment"].mean(), "Price change": change})
    summary = pd.DataFrame(rows)
    if summary.empty:
        style.note("No articles in the selected range.")
        return

    left, right = st.columns(2, gap="large")
    with left:
        style.section("Average net sentiment", "positive minus negative probability")
        st.plotly_chart(charts.compare_companies(summary), width="stretch", theme=None, config=PLOT_CONFIG)
    with right:
        style.section("Sentiment vs price change", "same date range")
        st.plotly_chart(charts.sentiment_vs_price(summary), width="stretch", theme=None, config=PLOT_CONFIG)

    style.section("Summary table")
    st.dataframe(summary.sort_values("Avg net sentiment", ascending=False), hide_index=True, width="stretch",
                 column_config={
                     "Positive %": st.column_config.NumberColumn(format="percent"),
                     "Negative %": st.column_config.NumberColumn(format="percent"),
                     "Avg net sentiment": st.column_config.NumberColumn(format="%+.2f"),
                     "Price change": st.column_config.NumberColumn(format="percent"),
                 })
    style.note("Six companies is far too few to conclude anything from the scatter plot. Testing whether news "
               "is followed by price moves is the market impact module, a later phase.")
