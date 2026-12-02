"""Company overview: KPIs, sentiment, price with news days."""

import pandas as pd
import streamlit as st

from app.components import charts, style
from app.components.charts import PLOT_CONFIG


def render(ctx):
    c = ctx.company()
    allf = ctx.filtered()
    news = allf[allf["company_id"] == ctx.company_id]
    px = ctx.prices_in_range(c["ticker"])

    style.page_head(f"{c['exchange']} · {c['ticker']}", c["company_name"],
                    [ctx.range_text(), f"{len(news)} articles after filters"])

    n = len(news)
    share = news["predicted_label"].value_counts(normalize=True) if n else {}
    net = news["net_sentiment"].mean() if n else None
    recent = news[news["market_date"] >= news["market_date"].max() - pd.Timedelta(days=30)] if n else news
    items = [
        ("Articles", f"{n}", f"{len(recent)} in last 30 days", ""),
        ("Positive", f"{share.get('positive', 0):.0%}" if n else "–", "of articles", "up" if n else ""),
        ("Negative", f"{share.get('negative', 0):.0%}" if n else "–", "of articles", "down" if n else ""),
        ("Net sentiment", f"{net:+.2f}" if net is not None else "–", "range −1 to +1", style.trend_class(net)),
    ]
    if len(px) >= 2:
        first, last = px["close"].iloc[0], px["close"].iloc[-1]
        chg = last / first - 1
        items.append(("Last close", f"{last:,.2f}", f"{chg:+.1%} over range", style.trend_class(chg)))
    else:
        items.append(("Last close", "–", "no prices in range", ""))
    style.kpis(items)

    if n == 0:
        style.note("No articles for this company in the selected range.")
    else:
        left, right = st.columns([1, 2], gap="large")
        with left:
            style.section("Sentiment split", f"{n} articles")
            st.plotly_chart(charts.sentiment_distribution(news), width="stretch", theme=None, config=PLOT_CONFIG)
            style.section("Most mentioned", "entities")
            ents = (news["entities"].dropna().str.split(",").explode().str.strip())
            ents = ents[~ents.str.contains(r"\[(?:COMPANY|DATE|PERCENT|MONEY)\]", regex=True)]
            name = ents.str.rsplit(" [", n=1).str[0]
            # drop spaCy's usual headline junk: bare numbers, quarters, 'YoY', very short tokens
            junk = name.str.fullmatch(r"(?i)[\d.,]+|q[1-4]( results?)?|fy\d+|yoy|qoq|.{0,2}")
            ents = ents[~junk]
            top = ents.value_counts().head(8)
            chips = "".join(f'<span class="chip">{style.esc(e.rsplit(" [", 1)[0])}<i>{v}</i></span>'
                            for e, v in top.items())
            st.markdown(chips or '<span class="note">none</span>', unsafe_allow_html=True)
        with right:
            style.section("Weekly sentiment", "bars = article count, line = average net sentiment")
            st.plotly_chart(charts.sentiment_timeline(news), width="stretch", theme=None, config=PLOT_CONFIG)

    style.section("Price and news", "dot colour = day's net sentiment · dot size = articles · hover for headlines")
    if px.empty:
        style.note("No price data in this range. Prices cover the last year.")
    else:
        st.plotly_chart(charts.price_with_news(px, charts.daily_news_summary(news)), width="stretch",
                        theme=None, config=PLOT_CONFIG)
        style.note("News published after 15:30 IST, or at the weekend, is placed on the next trading day.")
