"""Data view: what is stored, and a step-by-step trace of how one article was processed."""

from datetime import timedelta

import pandas as pd
import streamlit as st

from app.components import charts, style
from app.components.charts import PLOT_CONFIG
from app.components.style import NEG, NEU, POS
from src.data.preprocess import matched_aliases, noise_reason
from src.database import repository as repo
from src.database.models import db_path, get_connection, init_db
from src.utils.helpers import load_config


@st.cache_resource(show_spinner="Loading embedding model…")
def embedder():
    from src.nlp.embeddings import Embedder
    return Embedder()


def load_inventory():
    conn = get_connection()
    init_db(conn)
    out = repo.table_counts(conn), repo.inventory_by_company(conn), repo.top_sources(conn)
    conn.close()
    return out


def row(key: str, value_html: str) -> str:
    return f'<div class="trace-row"><div class="trace-key">{key}</div><div class="trace-val">{value_html}</div></div>'


def market_rule(published_utc: pd.Timestamp, market_date: str | None) -> str:
    cfg = load_config()["market"]
    local = published_utc + timedelta(hours=cfg["timezone_offset_hours"])
    reasons = []
    if (local.hour, local.minute) >= tuple(map(int, cfg["close_time"].split(":"))):
        reasons.append(f"after {cfg['close_time']} close")
    if local.weekday() >= 5:
        reasons.append("weekend")
    rule = ("moved to next trading day: " + ", ".join(reasons)) if reasons else "during or before trading hours: same day"
    return f'{style.esc(market_date)} <span class="m">({rule})</span>'


def prob_bars(art: dict) -> str:
    out = []
    for name, col, colour in [("positive", "positive_score", POS), ("negative", "negative_score", NEG),
                              ("neutral", "neutral_score", NEU)]:
        p = art.get(col) or 0
        out.append(f'<span class="m">{name:<9} {p:.3f}</span>'
                   f'<div class="bar"><div style="width:{p * 100:.1f}%;background:{colour}"></div></div>')
    return "".join(out)


def render_trace(art: dict):
    cfg = load_config()
    companies = cfg["companies"]
    names = {c["id"]: c["name"] for c in companies}
    published = pd.to_datetime(art["published_at"], utc=True) if art["published_at"] else None

    rows = []
    rows.append(row("1 · Source", f'{style.esc(art["source"] or "unknown")}<br>'
                    f'<span class="m">{style.esc((art["url"] or "")[:110])}</span>'))
    if published is not None:
        ist = published + timedelta(hours=5, minutes=30)
        rows.append(row("2 · Timestamp", f'<span class="m">UTC</span> {published:%d %b %Y %H:%M} &nbsp; '
                        f'<span class="m">IST</span> {ist:%d %b %Y %H:%M}<br>'
                        f'<span class="m">market date</span> {market_rule(published, art["market_date"])}'))
    else:
        rows.append(row("2 · Timestamp", '<span class="m">no publish time in source</span>'))

    reason = noise_reason(art["title"])
    rows.append(row("3 · Cleaning", f'{style.esc(art["title"])}<br><span class="m">noise check: '
                    f'{style.esc("flagged, " + reason) if reason else "passed, real news"}</span>'))

    aliases = matched_aliases(art["title"], companies)
    linked = "".join(f'<span class="chip">{style.esc(names[c])}<i>via "{style.esc(a)}"</i></span>'
                     for c, a in aliases.items())
    rows.append(row("4 · Company link", (linked or '<span class="m">no alias in headline</span>') +
                    f'<br><span class="m">stored under {style.esc(names.get(art["company_id"], art["company_id"]))} '
                    f'(the search query it came from)</span>'))

    d = cfg["dedup"]
    if art["is_noise"]:
        dup = '<span class="m">skipped: price pages are not compared</span>'
    elif art["duplicate_of"]:
        e = embedder().encode([art["title"], art["original_title"]])
        sim = float(e[0] @ e[1])
        dup = (f'repeat of an earlier article <span class="m">(similarity {sim:.3f} ≥ {d["similarity_threshold"]})'
               f'</span><br>{style.esc(art["original_title"])} <span class="m">· {style.esc(art["original_source"])}'
               f'</span>')
    else:
        dup = (f'original <span class="m">(no earlier article within {d["window_days"]} days above '
               f'{d["similarity_threshold"]} similarity)</span>')
    rows.append(row("5 · Duplicate check", dup))

    ents = "".join(f'<span class="chip">{style.esc(e["entity_text"])}<i>{style.esc(e["entity_type"])}</i></span>'
                   for e in art["entities"])
    rows.append(row("6 · Entities", ents or '<span class="m">none found</span>'))

    if art.get("predicted_label"):
        rows.append(row("7 · Sentiment", f'{style.esc(art["predicted_label"])} '
                        f'<span class="m">· {style.esc(art["model_name"])}</span><br>{prob_bars(art)}'))
    else:
        rows.append(row("7 · Sentiment", '<span class="m">not scored yet</span>'))

    rows.append(row("Stored as", f'<span class="m">article_id {art["article_id"]} · content_hash '
                    f'{art["content_hash"]}</span>'))
    st.markdown(f'<div class="trace">{"".join(rows)}</div>', unsafe_allow_html=True)


def render(ctx):
    counts, inv, sources = load_inventory()
    path = db_path()
    size = f"{path.stat().st_size / 1e6:.1f} MB" if path.exists() else "—"
    style.page_head("What is stored", "Data", [f"{path.name} · {size}", "SQLite"])

    n = counts["articles"] or 1
    style.kpis([
        ("Articles", f"{counts['articles']:,}", "headlines stored", ""),
        ("Scored", f"{counts['sentiment'] / n:.0%}", f"{counts['sentiment']:,} with sentiment", ""),
        ("Entities", f"{counts['entities']:,}", "extracted", ""),
        ("Price rows", f"{counts['market_prices']:,}", "daily OHLCV", ""),
        ("Runs", f"{counts['pipeline_runs']}", "pipeline runs logged", ""),
    ])

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        style.section("From stored to analysed", "whole database")
        stored = int(inv["stored"].sum())
        noise = int(inv["price_pages"].sum())
        dups = int(inv["duplicates"].sum())
        st.plotly_chart(charts.funnel([("stored", stored), ("minus price pages", stored - noise),
                                       ("minus repeated stories", stored - noise - dups)]),
                        width="stretch", theme=None, config=PLOT_CONFIG)
    with right:
        style.section("Top sources")
        st.dataframe(sources, hide_index=True, width="stretch", height=230)

    style.section("By company")
    inv_show = inv.copy()
    for col in ("oldest", "newest"):
        inv_show[col] = pd.to_datetime(inv_show[col], utc=True, errors="coerce").dt.strftime("%d %b %Y")
    st.dataframe(inv_show, hide_index=True, width="stretch", column_config={
        "company": "Company", "ticker": "Ticker", "stored": "Stored", "price_pages": "Price pages",
        "duplicates": "Repeats", "clean": "Clean", "with_sentiment": "Scored", "with_entities": "NER done",
        "oldest": "Oldest", "newest": "Newest", "last_price_date": "Last price"})

    # ---------------- trace
    style.section("Trace an article", "every processing step for one headline")
    arts = ctx.articles
    if arts.empty:
        style.note("No articles yet.")
        return
    f1, f2, f3 = st.columns([1, 1, 2])
    names = ctx.companies.set_index("company_id")["company_name"].to_dict()
    comp = f1.selectbox("Company", ["all"] + list(names), format_func=lambda c: "All companies" if c == "all" else names[c])
    kind = f2.selectbox("Show", ["all", "repeats", "price pages", "originals"])
    q = f3.text_input("Search", placeholder="part of a headline")
    pool = arts if comp == "all" else arts[arts["company_id"] == comp]
    if kind == "repeats":
        pool = pool[pool["duplicate_of"].notna() & (pool["is_noise"] == 0)]
    elif kind == "price pages":
        pool = pool[pool["is_noise"] == 1]
    elif kind == "originals":
        pool = pool[pool["duplicate_of"].isna() & (pool["is_noise"] == 0)]
    if q:
        pool = pool[pool["title"].str.contains(q, case=False, na=False, regex=False)]
    pool = pool.head(400)
    if pool.empty:
        style.note("No articles match.")
        return
    labels = {r.article_id: f"{r.published_ist:%d %b %y}  ·  {names[r.company_id]}  ·  {r.title[:90]}"
              if pd.notna(r.published_ist) else f"{names[r.company_id]}  ·  {r.title[:90]}"
              for r in pool.itertuples()}
    aid = st.selectbox("Article", list(labels), format_func=labels.get, label_visibility="collapsed")

    conn = get_connection()
    art = repo.load_article(conn, aid)
    conn.close()
    if art:
        render_trace(art)
