"""Plotly charts for the StockSage dashboard."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = {"positive": "#2E9E6A", "negative": "#D1495B", "neutral": "#8A94A6"}
ORDER = ["positive", "neutral", "negative"]
# red -> grey -> green for net sentiment (-1 .. +1)
DIVERGING = [[0.0, COLORS["negative"]], [0.5, "#C9CED6"], [1.0, COLORS["positive"]]]


def _style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.1, x=0), hovermode="closest")
    return fig


def sentiment_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["predicted_label"].value_counts().reindex(ORDER, fill_value=0)
    pct = (counts / max(counts.sum(), 1) * 100).round(1)
    fig = go.Figure(go.Bar(
        x=counts.index.str.title(), y=counts.values,
        marker_color=[COLORS[k] for k in counts.index],
        text=[f"{c} ({p}%)" for c, p in zip(counts.values, pct.values)], textposition="outside",
        hovertemplate="%{x}: %{y} articles<extra></extra>"))
    fig.update_layout(title="Sentiment distribution", yaxis_title="Articles", showlegend=False)
    fig.update_yaxes(range=[0, max(counts.max(), 1) * 1.25])
    return _style(fig)


def sentiment_timeline(df: pd.DataFrame, freq: str = "W-MON") -> go.Figure:
    """Stacked article counts per week + average net sentiment line."""
    d = df.dropna(subset=["market_date"]).copy()
    d["period"] = d["market_date"].dt.to_period(freq.split("-")[0]).dt.start_time
    counts = d.pivot_table(index="period", columns="predicted_label", values="article_id",
                           aggfunc="count", fill_value=0).reindex(columns=ORDER, fill_value=0)
    net = d.groupby("period")["net_sentiment"].mean()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for label in ORDER:
        fig.add_bar(x=counts.index, y=counts[label], name=label.title(), marker_color=COLORS[label],
                    hovertemplate=f"{label.title()}: %{{y}}<extra></extra>")
    fig.add_scatter(x=net.index, y=net.values, name="Avg net sentiment", mode="lines+markers",
                    line=dict(color="#3D5A80", width=2), secondary_y=True,
                    hovertemplate="Net sentiment: %{y:.2f}<extra></extra>")
    fig.update_yaxes(title_text="Articles", secondary_y=False)
    fig.update_yaxes(title_text="Net sentiment", range=[-1.05, 1.05], tickvals=[-1, -0.5, 0, 0.5, 1],
                     secondary_y=True, showgrid=False)
    _style(fig)
    fig.update_layout(title="Weekly news sentiment", barmode="stack", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15, x=0, yanchor="top"),
                      margin=dict(l=10, r=10, t=40, b=60))
    return fig


def daily_news_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trading day: number of articles, average net sentiment, top headlines."""
    d = df.dropna(subset=["market_date"]).sort_values("published_at")
    return d.groupby("market_date").agg(
        articles=("article_id", "count"),
        net_sentiment=("net_sentiment", "mean"),
        headlines=("title", lambda t: "<br>".join(f"• {x[:90]}" for x in list(t)[:4])),
    ).reset_index()


def price_with_news(prices: pd.DataFrame, daily: pd.DataFrame, ticker: str) -> go.Figure:
    """Closing price line; dots on days with news, coloured by that day's net sentiment."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.04)
    fig.add_scatter(x=prices["timestamp"], y=prices["close"], name="Close", mode="lines",
                    line=dict(color="#3D5A80", width=1.8),
                    hovertemplate="%{x|%d %b %Y}<br>Close: ₹%{y:,.2f}<extra></extra>", row=1, col=1)

    m = daily.merge(prices[["timestamp", "close"]], left_on="market_date", right_on="timestamp", how="inner")
    if not m.empty:
        fig.add_scatter(
            x=m["timestamp"], y=m["close"], mode="markers", name="News day",
            marker=dict(size=(6 + m["articles"].clip(upper=8) * 2.5), color=m["net_sentiment"],
                        colorscale=DIVERGING, cmin=-1, cmax=1, line=dict(width=1, color="white"),
                        colorbar=dict(title="Net<br>sentiment", len=0.6, y=0.65, thickness=12)),
            customdata=m[["articles", "net_sentiment", "headlines"]].values,
            hovertemplate=("%{x|%d %b %Y} · %{customdata[0]} article(s) · net %{customdata[1]:.2f}"
                           "<br>%{customdata[2]}<extra></extra>"), row=1, col=1)

    fig.add_bar(x=prices["timestamp"], y=prices["volume"], name="Volume", marker_color="#9AA5B1",
                hovertemplate="Volume: %{y:,.0f}<extra></extra>", row=2, col=1)
    fig.update_layout(title=f"{ticker} price with news days", showlegend=False)
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return _style(fig, height=520)


def compare_companies(summary: pd.DataFrame) -> go.Figure:
    s = summary.sort_values("Avg net sentiment")
    fig = go.Figure(go.Bar(
        x=s["Avg net sentiment"], y=s["Company"], orientation="h",
        marker=dict(color=s["Avg net sentiment"], colorscale=DIVERGING, cmin=-0.6, cmax=0.6),
        text=s["Avg net sentiment"].map(lambda v: f"{v:+.2f}"), textposition="outside",
        hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    lim = max(0.3, s["Avg net sentiment"].abs().max() * 1.3)
    fig.update_layout(title="Average net sentiment by company", xaxis_title="Net sentiment (−1 to +1)")
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor="#8A94A6")
    return _style(fig)
