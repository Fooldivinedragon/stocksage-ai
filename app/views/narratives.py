"""Narratives view: groups of related articles that develop over time, with summaries."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, style
from app.components.charts import PLOT_CONFIG
from src.database.models import get_connection, init_db


def load(company_id: str):
    conn = get_connection()
    init_db(conn)
    narr = pd.read_sql("""SELECT n.*, s.summary_model, s.numbers_check, s.sources FROM narratives n
                          LEFT JOIN summaries s ON s.target_type = 'narrative' AND s.target_id = n.narrative_id
                          WHERE n.company_id = ? ORDER BY n.last_seen DESC""", conn, params=(company_id,))
    members = pd.read_sql("""SELECT na.narrative_id, a.title, a.published_at, a.source, a.url
                             FROM narrative_articles na JOIN articles a ON a.article_id = na.article_id
                             JOIN narratives n ON n.narrative_id = na.narrative_id
                             WHERE n.company_id = ?""", conn, params=(company_id,))
    conn.close()
    for col in ("first_seen", "last_seen"):
        narr[col] = pd.to_datetime(narr[col], utc=True, errors="coerce")
    members["published_at"] = pd.to_datetime(members["published_at"], utc=True, errors="coerce")
    return narr, members


def timeline(narr: pd.DataFrame, members: pd.DataFrame) -> go.Figure:
    top = narr.sort_values("n_articles", ascending=False).head(14)
    names = dict(zip(top.narrative_id, top.topic_name.str.slice(0, 42)))
    m = members[members.narrative_id.isin(names)]
    fig = go.Figure()
    for nid, g in m.groupby("narrative_id"):
        row = top[top.narrative_id == nid].iloc[0]
        colour = charts.POS if (row.avg_sentiment or 0) > 0.15 else charts.NEG if (row.avg_sentiment or 0) < -0.15 else "#8a8a8a"
        fig.add_scatter(x=g.published_at, y=[names[nid]] * len(g), mode="markers", name=names[nid],
                        marker=dict(size=7, color=colour, opacity=0.8, line=dict(width=0)),
                        customdata=g.title.str.slice(0, 90), hovertemplate="%{x|%d %b %Y}<br>%{customdata}<extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=list(names.values())[::-1], showgrid=False)
    return charts._style(fig, height=max(240, 30 * len(names) + 60))


def render(ctx):
    c = ctx.company()
    narr, members = load(ctx.company_id)
    if ctx.start:
        narr = narr[(narr.last_seen.dt.date >= ctx.start) & (narr.first_seen.dt.date <= ctx.end)]
    style.page_head(f"Narratives · {c['ticker']}", c["company_name"],
                    [ctx.range_text(), f"{len(narr)} narratives"])
    if narr.empty:
        style.note("No narratives in this range yet. Run the pipeline to detect them.")
        return

    counts = narr.status.value_counts()
    style.kpis([("Narratives", f"{len(narr)}", "in range", ""),
                ("Emerging", f"{counts.get('emerging', 0)}", "started in last 30 days", ""),
                ("Active", f"{counts.get('active', 0)}", "new articles in last 30 days", ""),
                ("Articles", f"{int(narr.n_articles.sum())}", "grouped into narratives", "")])

    style.section("Timeline", "largest 14 narratives · each dot is an article · colour = average sentiment")
    st.plotly_chart(timeline(narr, members), width="stretch", theme=None, config=PLOT_CONFIG)
    style.note("Narratives are found by clustering headline embeddings with a time penalty, so stories months "
               "apart are kept separate. Keywords come from class-based TF-IDF.")

    f1, f2 = st.columns([1, 1])
    order = f1.selectbox("Sort by", ["Most recent", "Largest", "Most negative", "Most positive"])
    status = f2.multiselect("Status", ["emerging", "active", "fading"], default=["emerging", "active", "fading"])
    view = narr[narr.status.isin(status)]
    view = {"Most recent": view.sort_values("last_seen", ascending=False),
            "Largest": view.sort_values("n_articles", ascending=False),
            "Most negative": view.sort_values("avg_sentiment"),
            "Most positive": view.sort_values("avg_sentiment", ascending=False)}[order]

    style.section(f"{len(view)} narratives")
    for r in view.head(30).itertuples():
        sent = r.avg_sentiment or 0
        cls = "up" if sent > 0.15 else "down" if sent < -0.15 else "flat"
        flag = (f'<span class="tag" style="color:var(--neg)">numbers not in sources: {style.esc(r.numbers_check)}</span>'
                if r.numbers_check else "")
        model = "extractive" if (r.summary_model or "").startswith("extractive") else "AI summary"
        st.markdown(
            f'<div class="narr"><div class="narr-top"><div><span class="tag {r.status}">{r.status}</span>'
            f'<span class="narr-title">{style.esc(r.topic_name)}</span></div>'
            f'<div class="narr-meta">{r.first_seen:%d %b %Y} – {r.last_seen:%d %b %Y} · {r.n_articles} articles · '
            f'<span class="{cls}">net {sent:+.2f}</span></div></div>'
            f'<div class="narr-body">{style.esc(r.description or "")}</div>'
            f'<div class="narr-meta">keywords: {style.esc(r.keywords)} · {model} {flag}</div></div>',
            unsafe_allow_html=True)
        with st.expander(f"Source headlines ({r.n_articles})"):
            srcs = json.loads(r.sources) if r.sources else []
            if srcs:
                st.markdown("".join(f'<div class="src"><b>[{i}]</b>{style.esc(h)}</div>' for i, h in enumerate(srcs, 1)),
                            unsafe_allow_html=True)
            g = members[members.narrative_id == r.narrative_id].sort_values("published_at", ascending=False)
            st.dataframe(g[["published_at", "title", "source"]], hide_index=True, width="stretch",
                         column_config={"published_at": st.column_config.DatetimeColumn("Published", format="DD MMM YY")})
