"""Plotly charts for the StockSage dashboard (dark, minimal)."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.components.style import ACCENT, NEG, NEU, POS

COLORS = {"positive": POS, "negative": NEG, "neutral": NEU}
ORDER = ["positive", "neutral", "negative"]
DIVERGING = [[0.0, NEG], [0.5, "#3a3a3a"], [1.0, POS]]
GRID, AXIS, TICK = "#191919", "#2a2a2a", "#7a7a7a"
MONO = "IBM Plex Mono, ui-monospace, monospace"
SANS = "IBM Plex Sans, system-ui, sans-serif"

# pass to st.plotly_chart(config=...) to hide the plotly toolbar
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}


def _style(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=4, r=4, t=8, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, color=TICK, size=11.5),
        showlegend=legend, hovermode="closest",
        legend=dict(orientation="h", y=-0.12, x=0, yanchor="top", font=dict(family=MONO, size=11, color=TICK)),
        hoverlabel=dict(bgcolor="#111111", bordercolor="#333333", font=dict(family=MONO, size=12, color="#e4e4e4")),
        bargap=0.25,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(family=MONO, size=11),
                     showline=True, ticks="")
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(family=MONO, size=11),
                     title_font=dict(size=11, color=TICK), automargin=True)
    fig.update_xaxes(automargin=True)
    return fig


def sentiment_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["predicted_label"].value_counts().reindex(ORDER, fill_value=0)
    total = max(counts.sum(), 1)
    fig = go.Figure(go.Bar(
        y=counts.index.str.title(), x=counts.values, orientation="h",
        marker_color=[COLORS[k] for k in counts.index], marker_line_width=0,
        text=[f"{c}  {c / total:.0%}" for c in counts.values], textposition="outside",
        textfont=dict(family=MONO, size=12, color="#cfcfcf"), cliponaxis=False,
        hovertemplate="%{y}: %{x} articles<extra></extra>"))
    fig.update_xaxes(range=[0, max(counts.max(), 1) * 1.7], showgrid=False, showticklabels=False, showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, height=200)


def sentiment_timeline(df: pd.DataFrame) -> go.Figure:
    """Stacked article counts per week + average net sentiment line."""
    d = df.dropna(subset=["market_date"]).copy()
    d["period"] = d["market_date"].dt.to_period("W").dt.start_time
    counts = d.pivot_table(index="period", columns="predicted_label", values="article_id",
                           aggfunc="count", fill_value=0).reindex(columns=ORDER, fill_value=0)
    net = d.groupby("period")["net_sentiment"].mean()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for label in ORDER:
        fig.add_bar(x=counts.index, y=counts[label], name=label, marker_color=COLORS[label], marker_line_width=0,
                    hovertemplate=f"{label}: %{{y}}<extra></extra>")
    fig.add_scatter(x=net.index, y=net.values, name="avg net sentiment", mode="lines+markers",
                    line=dict(color=ACCENT, width=1.5), marker=dict(size=4), secondary_y=True,
                    hovertemplate="net %{y:+.2f}<extra></extra>")
    fig.update_layout(barmode="stack", hovermode="x unified")
    fig.update_yaxes(title_text="articles", secondary_y=False)
    fig.update_yaxes(title_text="net", range=[-1.05, 1.05], tickvals=[-1, 0, 1], secondary_y=True, showgrid=False)
    return _style(fig, height=280, legend=True)


def daily_news_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per trading day: number of articles, average net sentiment, top headlines."""
    d = df.dropna(subset=["market_date"]).sort_values("published_at")
    return d.groupby("market_date").agg(
        articles=("article_id", "count"),
        net_sentiment=("net_sentiment", "mean"),
        headlines=("title", lambda t: "<br>".join(f"- {x[:88]}" for x in list(t)[:4])),
    ).reset_index()


def price_with_news(prices: pd.DataFrame, daily: pd.DataFrame) -> go.Figure:
    """Closing price line; dots on days with news, coloured by that day's net sentiment."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.03)
    fig.add_scatter(x=prices["timestamp"], y=prices["close"], mode="lines", line=dict(color="#d6d6d6", width=1.3),
                    hovertemplate="%{x|%d %b %Y}  close %{y:,.2f}<extra></extra>", row=1, col=1)

    m = daily.merge(prices[["timestamp", "close"]], left_on="market_date", right_on="timestamp", how="inner")
    if not m.empty:
        fig.add_scatter(
            x=m["timestamp"], y=m["close"], mode="markers",
            marker=dict(size=(5 + m["articles"].clip(upper=8) * 2.2), color=m["net_sentiment"],
                        colorscale=DIVERGING, cmin=-1, cmax=1, line=dict(width=1, color="#0a0a0a"),
                        colorbar=dict(title=dict(text="net", font=dict(family=MONO, size=11, color=TICK)),
                                      len=0.55, y=0.68, thickness=8, outlinewidth=0,
                                      tickfont=dict(family=MONO, size=10, color=TICK), tickvals=[-1, 0, 1])),
            customdata=m[["articles", "net_sentiment", "headlines"]].values,
            hovertemplate=("%{x|%d %b %Y}  ·  %{customdata[0]} article(s)  ·  net %{customdata[1]:+.2f}"
                           "<br>%{customdata[2]}<extra></extra>"), row=1, col=1)

    fig.add_bar(x=prices["timestamp"], y=prices["volume"], marker_color="#2b2b2b", marker_line_width=0,
                hovertemplate="volume %{y:,.0f}<extra></extra>", row=2, col=1)
    fig.update_yaxes(title_text="close", row=1, col=1)
    fig.update_yaxes(title_text="vol", row=2, col=1, showticklabels=False)
    return _style(fig, height=500)


def compare_companies(summary: pd.DataFrame) -> go.Figure:
    s = summary.sort_values("Avg net sentiment")
    fig = go.Figure(go.Bar(
        x=s["Avg net sentiment"], y=s["Company"], orientation="h", marker_line_width=0,
        marker_color=[POS if v > 0 else NEG for v in s["Avg net sentiment"]],
        text=s["Avg net sentiment"].map(lambda v: f"{v:+.2f}"), textposition="outside",
        textfont=dict(family=MONO, size=12, color="#cfcfcf"), cliponaxis=False,
        hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    lim = max(0.3, s["Avg net sentiment"].abs().max() * 1.8)
    fig.update_xaxes(range=[-lim, lim], zeroline=True, zerolinecolor="#3a3a3a", zerolinewidth=1)
    fig.update_yaxes(showgrid=False, ticklabelstandoff=8)
    return _style(fig, height=300)


def sentiment_vs_price(summary: pd.DataFrame) -> go.Figure:
    s = summary.dropna(subset=["Price change"])
    fig = go.Figure(go.Scatter(
        x=s["Avg net sentiment"], y=s["Price change"] * 100, mode="markers+text", text=s["Company"],
        textposition="top center", textfont=dict(family=MONO, size=11, color="#bdbdbd"),
        marker=dict(size=9, color=ACCENT, line=dict(width=0)),
        hovertemplate="%{text}<br>net %{x:+.2f}<br>price %{y:+.1f}%<extra></extra>", cliponaxis=False))
    x, y = s["Avg net sentiment"], s["Price change"] * 100
    xpad, ypad = max((x.max() - x.min()) * 0.25, 0.05), max((y.max() - y.min()) * 0.2, 2)
    fig.update_xaxes(title_text="avg net sentiment", zeroline=True, zerolinecolor="#3a3a3a",
                     range=[x.min() - xpad, x.max() + xpad])
    fig.update_yaxes(title_text="price change %", zeroline=True, zerolinecolor="#3a3a3a",
                     range=[y.min() - ypad, y.max() + ypad])
    return _style(fig, height=300)


def funnel(steps: list[tuple[str, int]]) -> go.Figure:
    labels, values = zip(*steps) if steps else ([], [])
    fig = go.Figure(go.Bar(
        y=list(labels), x=list(values), orientation="h", marker_line_width=0,
        marker_color=["#4a4a4a"] * (len(values) - 1) + [ACCENT] if values else [],
        text=[f"{v:,}" for v in values], textposition="outside", textfont=dict(family=MONO, size=12, color="#cfcfcf"), cliponaxis=False,
        hovertemplate="%{y}: %{x:,}<extra></extra>"))
    fig.update_xaxes(range=[0, max(values or [1]) * 1.2], showgrid=False, showticklabels=False, showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, height=40 + 38 * len(values))


def step_durations(durations: dict) -> go.Figure:
    names, secs = list(durations), list(durations.values())
    fig = go.Figure(go.Bar(
        y=names, x=secs, orientation="h", marker_color="#4a4a4a", marker_line_width=0,
        text=[f"{s:.1f}s" for s in secs], textposition="outside", textfont=dict(family=MONO, size=12, color="#cfcfcf"), cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f}s<extra></extra>"))
    fig.update_xaxes(range=[0, max(secs or [1]) * 1.25], showgrid=False, showticklabels=False, showline=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, height=40 + 34 * len(names))
