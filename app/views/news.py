"""News feed for one company, with FinBERT probabilities."""

import streamlit as st

from app.components import style
from src.nlp.event_classifier import label_name


def render(ctx):
    c = ctx.company()
    allf = ctx.filtered()
    news = allf[allf["company_id"] == ctx.company_id]

    style.page_head(f"News · {c['ticker']}", c["company_name"], [ctx.range_text()])

    f1, f2 = st.columns([2, 3])
    labels = f1.multiselect("Sentiment", ["positive", "neutral", "negative"],
                            default=["positive", "neutral", "negative"])
    query = f2.text_input("Search headlines", placeholder="results, CEO, JLR …")
    feed = news[news["predicted_label"].isin(labels)]
    if query:
        feed = feed[feed["title"].str.contains(query, case=False, na=False, regex=False)]

    style.section(f"{len(feed)} articles", "positive / negative / neutral = FinBERT probabilities behind each label")
    feed = feed.assign(event=feed["event_type"].map(label_name))
    st.dataframe(
        feed[["published_ist", "predicted_label", "event", "novelty_label", "title", "positive_score",
              "negative_score", "neutral_score", "source", "entities", "url"]],
        width="stretch", hide_index=True, height=620,
        column_config={
            "published_ist": st.column_config.DatetimeColumn("Published IST", format="DD MMM YY  HH:mm", width="small"),
            "predicted_label": st.column_config.TextColumn("Label", width="small"),
            "event": st.column_config.TextColumn("Event", width="small"),
            "novelty_label": st.column_config.TextColumn("Novelty", width="small"),
            "title": st.column_config.TextColumn("Headline", width="large"),
            "positive_score": st.column_config.ProgressColumn("Pos", min_value=0, max_value=1, format="%.2f", width="small"),
            "negative_score": st.column_config.ProgressColumn("Neg", min_value=0, max_value=1, format="%.2f", width="small"),
            "neutral_score": st.column_config.ProgressColumn("Neu", min_value=0, max_value=1, format="%.2f", width="small"),
            "source": st.column_config.TextColumn("Source", width="small"),
            "entities": st.column_config.TextColumn("Entities", width="medium"),
            "url": st.column_config.LinkColumn("Link", display_text="open", width="small"),
        })
