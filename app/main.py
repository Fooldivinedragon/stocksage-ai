"""StockSage AI - MVP dashboard.

Run from the project root:
    .venv\\Scripts\\streamlit.exe run app/main.py
"""

import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.components import charts  # noqa: E402
from src.database import repository as repo  # noqa: E402
from src.database.models import db_path, get_connection  # noqa: E402

st.set_page_config(page_title="StockSage AI", page_icon="📈", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data(ttl=300, show_spinner="Loading data…")
def load_all():
    conn = get_connection()
    companies = repo.load_companies(conn)
    articles = repo.load_articles_with_sentiment(conn)
    prices = {t: repo.load_prices(conn, t) for t in companies["ticker"]}
    conn.close()
    # show times in IST
    articles["published_ist"] = (articles["published_at"] + pd.Timedelta(hours=5, minutes=30)).dt.tz_localize(None)
    return companies, articles, prices


if not db_path().exists():
    st.error("No database yet. Run the pipeline first:\n\n"
             "`.venv\\Scripts\\python.exe -m src.pipeline`")
    st.stop()

companies, articles, prices = load_all()
if articles.empty:
    st.warning("The database has no articles. Run `python -m src.pipeline`.")
    st.stop()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📈 StockSage AI")
    st.caption("Financial news intelligence · MVP")

    names = companies.set_index("company_id")["company_name"].to_dict()
    company_id = st.selectbox("Company", list(names), format_func=names.get)

    newest = articles["market_date"].max().date()
    oldest = articles["market_date"].min().date()
    default_start = max(oldest, newest - timedelta(days=365))
    picked = st.date_input("News date range", value=(default_start, newest),
                           min_value=oldest, max_value=newest)
    start, end = (picked if isinstance(picked, tuple) and len(picked) == 2 else (default_start, newest))

    hide_dups = st.toggle("Hide repeated stories", value=True,
                          help="Near-duplicates: the same story reported by several outlets.")
    hide_noise = st.toggle("Hide price pages", value=True,
                           help="Headlines like 'TCS Share Price - Live NSE' that aren't news.")

    st.divider()
    if st.button("Reload data", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.caption("Sentiment describes the tone of the news. It is **not** a price prediction "
               "or investment advice.")


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    m = (df["market_date"].dt.date >= start) & (df["market_date"].dt.date <= end)
    if hide_dups:
        m &= df["duplicate_of"].isna()
    if hide_noise:
        m &= df["is_noise"] == 0
    return df[m]


all_filtered = apply_filters(articles)
news = all_filtered[all_filtered["company_id"] == company_id]
company = companies.set_index("company_id").loc[company_id]
px = prices.get(company["ticker"], pd.DataFrame())
px_range = px[(px["timestamp"].dt.date >= start) & (px["timestamp"].dt.date <= end)] if not px.empty else px


# ---------------------------------------------------------------- header + metrics
st.title(f"{company['company_name']}")
st.caption(f"{company['exchange']}: {company['ticker']} · news from {start:%d %b %Y} to {end:%d %b %Y}")

n = len(news)
share = news["predicted_label"].value_counts(normalize=True) if n else pd.Series(dtype=float)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Articles", n)
c2.metric("Positive", f"{share.get('positive', 0):.0%}")
c3.metric("Negative", f"{share.get('negative', 0):.0%}")
c4.metric("Avg net sentiment", f"{news['net_sentiment'].mean():+.2f}" if n else "–",
          help="Positive probability minus negative probability, averaged. Ranges from −1 to +1.")
if len(px_range) >= 2:
    first, last = px_range["close"].iloc[0], px_range["close"].iloc[-1]
    c5.metric("Last close", f"₹{last:,.2f}", f"{(last / first - 1):+.1%} in range")
else:
    c5.metric("Last close", "–")


# ---------------------------------------------------------------- tabs
tab_overview, tab_feed, tab_compare = st.tabs(["📊 Overview", "📰 News feed", "🏢 Compare companies"])

with tab_overview:
    if n == 0:
        st.info("No articles for this company in the selected range.")
    else:
        left, right = st.columns([1, 2])
        left.plotly_chart(charts.sentiment_distribution(news), width="stretch")
        right.plotly_chart(charts.sentiment_timeline(news), width="stretch")

    if px_range.empty:
        st.info("No price data for this range. Prices cover the last year; widen or move the date range.")
    else:
        st.plotly_chart(charts.price_with_news(px_range, charts.daily_news_summary(news), company["ticker"]),
                        width="stretch")
        st.caption("Each dot is a trading day with news. Colour = that day's average net sentiment, "
                   "size = number of articles. News after 3:30 pm IST is counted for the next trading day. "
                   "Hover a dot to see the headlines.")

with tab_feed:
    f1, f2 = st.columns([2, 3])
    labels = f1.multiselect("Sentiment", ["positive", "neutral", "negative"],
                            default=["positive", "neutral", "negative"], format_func=str.title)
    query = f2.text_input("Search headlines", placeholder="e.g. results, CEO, JLR")
    feed = news[news["predicted_label"].isin(labels)]
    if query:
        feed = feed[feed["title"].str.contains(query, case=False, na=False, regex=False)]

    st.caption(f"{len(feed)} articles. The three probability columns show *why* FinBERT chose each label.")
    st.dataframe(
        feed[["published_ist", "predicted_label", "title", "positive_score", "negative_score",
              "neutral_score", "source", "entities", "url"]],
        width="stretch", hide_index=True, height=560,
        column_config={
            "published_ist": st.column_config.DatetimeColumn("Published (IST)", format="DD MMM YYYY, HH:mm"),
            "predicted_label": st.column_config.TextColumn("Sentiment"),
            "title": st.column_config.TextColumn("Headline", width="large"),
            "positive_score": st.column_config.ProgressColumn("Positive", min_value=0, max_value=1, format="%.2f"),
            "negative_score": st.column_config.ProgressColumn("Negative", min_value=0, max_value=1, format="%.2f"),
            "neutral_score": st.column_config.ProgressColumn("Neutral", min_value=0, max_value=1, format="%.2f"),
            "source": "Source",
            "entities": st.column_config.TextColumn("Entities", width="medium"),
            "url": st.column_config.LinkColumn("Link", display_text="open"),
        })

with tab_compare:
    rows = []
    for cid, g in all_filtered.groupby("company_id"):
        t = companies.set_index("company_id").loc[cid, "ticker"]
        p = prices.get(t, pd.DataFrame())
        p = p[(p["timestamp"].dt.date >= start) & (p["timestamp"].dt.date <= end)] if not p.empty else p
        change = (p["close"].iloc[-1] / p["close"].iloc[0] - 1) if len(p) >= 2 else None
        vc = g["predicted_label"].value_counts(normalize=True)
        rows.append({"Company": names[cid], "Articles": len(g),
                     "Positive %": vc.get("positive", 0), "Negative %": vc.get("negative", 0),
                     "Avg net sentiment": g["net_sentiment"].mean(), "Price change": change})
    summary = pd.DataFrame(rows)
    if summary.empty:
        st.info("No articles in the selected range.")
    else:
        st.plotly_chart(charts.compare_companies(summary), width="stretch")
        st.dataframe(summary.sort_values("Avg net sentiment", ascending=False), hide_index=True, width="stretch",
                     column_config={
                         "Positive %": st.column_config.NumberColumn(format="percent"),
                         "Negative %": st.column_config.NumberColumn(format="percent"),
                         "Avg net sentiment": st.column_config.NumberColumn(format="%+.2f"),
                         "Price change": st.column_config.NumberColumn(format="percent"),
                     })
        st.caption("Comparing sentiment with price change over the same range is descriptive only. "
                   "Testing whether news actually moves prices is the market-impact module (later phase).")
