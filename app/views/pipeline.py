"""Pipeline view: run data collection and processing from the dashboard and watch it work."""

import re
from datetime import datetime

import pandas as pd
import streamlit as st

from app.components import charts, style
from app.components.charts import PLOT_CONFIG
from src.database import repository as repo
from src.database.models import get_connection, init_db
from src.utils.helpers import load_config

STAGES = [
    ("collect", "Collect", "Google News RSS, 3 queries per company"),
    ("clean", "Clean", "strip sources, flag price pages, drop exact copies"),
    ("deduplicate", "Deduplicate", "MiniLM embeddings, same story within 3 days"),
    ("sentiment", "Sentiment", "FinBERT positive / negative / neutral"),
    ("entities", "Entities", "spaCy + company alias linking"),
    ("events", "Events", "12 event types, trained classifier"),
    ("novelty", "Novelty", "new / update / repeat vs earlier news"),
    ("narratives", "Narratives", "time-aware clustering + summaries"),
    ("prices", "Prices", "yfinance daily OHLCV + NIFTY 50"),
    ("index", "Index", "FAISS search index for the chatbot"),
    ("impact", "Impact", "event study and prediction test"),
]


def stage_stat(key: str, stats: dict) -> str:
    d = stats.get("durations", {}).get(key)
    t = f" · {d:.0f}s" if d is not None else ""
    nov = stats.get("novelty") or {}
    text = {
        "collect": f"{stats['raw']:,} headlines" if "raw" in stats else None,
        "clean": f"{stats['new']:,} new stored" if "new" in stats else None,
        "deduplicate": f"{stats['near_duplicates']} repeats" if "near_duplicates" in stats else None,
        "sentiment": f"{stats['sentiment_new']} scored" if "sentiment_new" in stats else None,
        "entities": f"{stats['entities_new']} entities" if "entities_new" in stats else None,
        "events": f"{stats['events_new']} classified" if "events_new" in stats else None,
        "novelty": f"{nov.get('new', 0)} new · {nov.get('update', 0)} upd" if nov else None,
        "narratives": f"{stats['narratives']} found" if "narratives" in stats else None,
        "prices": f"{stats['price_rows']:,} rows" if "price_rows" in stats else None,
        "index": f"{stats['index']['headlines']:,} docs" if "index" in stats else None,
        "impact": f"{stats['impact_news_days']:,} news days" if "impact_news_days" in stats else None,
    }[key]
    return (text + t) if text else "not run"


def render_stages(state: dict[str, tuple[str, str]]) -> str:
    cells = []
    for i, (key, name, desc) in enumerate(STAGES, 1):
        status, stat = state.get(key, ("idle", ""))
        cells.append(f'<div class="stage {status}"><div class="s-num">{i:02d}</div>'
                     f'<div class="s-name">{name}</div><div class="s-desc">{desc}</div>'
                     f'<div class="s-stat">{style.esc(stat)}</div></div>')
    return f'<div class="stages">{"".join(cells)}</div>'


def render_log(lines: list[str]) -> str:
    out = []
    for ln in lines:
        e = style.esc(ln)
        if re.match(r"^\s*\[\w+\]$", ln.strip()):
            e = f'<span class="h">{e.strip()}</span>'
        elif ln.strip().startswith("!"):
            e = f'<span class="e">{e}</span>'
        out.append(e)
    return f'<div class="log">{chr(10).join(out) or "waiting…"}</div>'


def load_runs() -> pd.DataFrame:
    conn = get_connection()
    init_db(conn)
    runs = repo.load_runs(conn, limit=25)
    conn.close()
    return runs


def ist(ts) -> str:
    return (ts + pd.Timedelta(hours=5, minutes=30)).strftime("%d %b %Y  %H:%M") if pd.notna(ts) else "—"


def backfill_running(status: dict) -> bool:
    if status.get("state") not in ("running", "processing"):
        return False
    ts = pd.to_datetime(status.get("updated_at"), utc=True, errors="coerce")
    return pd.notna(ts) and (pd.Timestamp.now(tz="UTC") - ts).total_seconds() < 300


def start_backfill(retry_empty: bool):
    import os
    import subprocess
    import sys

    from src.data.backfill import LOG_FILE
    from src.utils.helpers import ROOT

    args = [sys.executable, "-m", "src.data.backfill"] + (["--retry-empty"] if retry_empty else [])
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    with open(LOG_FILE, "w", encoding="utf-8") as out:
        subprocess.Popen(args, cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT, creationflags=flags,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})


def render_backfill():
    import plotly.graph_objects as go

    from src.data.backfill import LOG_FILE, progress_grid, read_status

    status = read_status()
    running = backfill_running(status)
    style.section("Historical backfill", "Google News searched month by month · runs in the background")
    c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    if status:
        done, total = status.get("done", 0), max(status.get("total", 0), 1)
        c1.markdown(f'<div class="narr-meta">state <b style="color:var(--text)">{status.get("state")}</b> · '
                    f'{done}/{status.get("total", 0)} searches · {status.get("items", 0):,} headlines · '
                    f'{status.get("new", 0):,} new · {status.get("current", "")}</div>', unsafe_allow_html=True)
        c1.progress(min(done / total, 1.0))
    else:
        c1.markdown('<div class="narr-meta">never run</div>', unsafe_allow_html=True)
    retry = c2.checkbox("Retry empty months", value=False, disabled=running)
    if c3.button("Running…" if running else "Start backfill", disabled=running, width="stretch"):
        start_backfill(retry)
        st.toast("Backfill started in the background")
        st.rerun()

    conn = get_connection()
    init_db(conn)
    grid = progress_grid(conn)
    conn.close()
    if not grid.empty:
        fig = go.Figure(go.Heatmap(z=grid.values, x=list(grid.columns), y=list(grid.index),
                                   colorscale=[[0, "#111111"], [0.15, "#3a2f17"], [1, "#d9a441"]],
                                   hovertemplate="%{y} %{x}: %{z} headlines<extra></extra>", showscale=False, xgap=1, ygap=1))
        st.plotly_chart(charts._style(fig, height=60 + 26 * len(grid)), width="stretch", theme=None, config=PLOT_CONFIG)
        style.note("Headlines found per company per month. Dark cells are months with few results; "
                   "use 'Retry empty months' if Google rate-limited some searches.")
    if running or status.get("state") in ("failed",):
        try:
            tail = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[-14:]
        except OSError:
            tail = []
        st.markdown(render_log(tail), unsafe_allow_html=True)
        if running and st.button("Refresh progress"):
            st.rerun()


def render_model_tools(ctx):
    from src.nlp import event_classifier as ec
    from src.utils import llm

    style.section("Models", "event classifier training and analysis")
    c1, c2, c3 = st.columns(3)
    if c1.button("Get 300 AI label suggestions", width="stretch", disabled=not llm.available()):
        import pandas as pd_
        conn = get_connection()
        todo = pd_.read_sql("""SELECT a.article_id, a.title FROM articles a LEFT JOIN label_suggestions s
                               ON s.item_id = a.article_id AND s.task = 'event'
                               WHERE s.item_id IS NULL AND a.is_noise = 0 AND a.duplicate_of IS NULL
                               ORDER BY RANDOM() LIMIT 300""", conn)
        with st.spinner("Asking the LLM in batches of 40…"):
            got = ec.llm_suggest(list(zip(todo.article_id, todo.title)), log=lambda m: None)
        conn.executemany("INSERT OR REPLACE INTO label_suggestions (task, item_id, label, source) VALUES ('event', ?, ?, ?)",
                         [(k, v, llm.model_name()) for k, v in got.items()])
        conn.commit()
        conn.close()
        st.session_state["pipeline_flash"] = f"Stored {len(got)} AI label suggestions."
        st.rerun()
    if c2.button("Retrain event classifier", width="stretch"):
        conn = get_connection()
        lines = []
        with st.spinner("Training and re-labelling all articles…"):
            try:
                rep = ec.train(conn, log=lines.append)
                n = ec.classify_articles(conn, only_missing=False, log=lines.append)
                st.session_state["pipeline_flash"] = (
                    f"Classifier retrained on {rep['trained_on']} labels: macro-F1 {rep['model']['macro_f1']:.3f} "
                    f"(zero-shot {rep['baseline_zero_shot']['macro_f1']:.3f}); {n} articles re-labelled.")
            except Exception as ex:  # noqa: BLE001
                st.session_state["pipeline_flash"] = f"Training failed: {ex}"
        conn.close()
        ctx.reload()
        st.rerun()
    if c3.button("Re-run impact analysis", width="stretch"):
        from src.analysis.event_study import run_analysis
        conn = get_connection()
        with st.spinner("Running event study…"):
            rep = run_analysis(conn)
        conn.close()
        st.session_state["pipeline_flash"] = f"Impact analysis updated: {rep['news_days']} news days."
        st.rerun()


def render(ctx):
    runs = load_runs()
    last = runs.iloc[0].to_dict() if len(runs) else None
    style.page_head("Data collection and processing", "Pipeline",
                    [f"last run #{last['run_id']} · {last['status']} · {ist(last['finished_at'] or last['started_at'])} IST"
                     if last else "no runs recorded yet"])

    if msg := st.session_state.pop("pipeline_flash", None):
        style.note(msg)

    stage_ph = st.empty()
    last_stats = last["stats"] if last else {}
    stage_ph.markdown(render_stages({k: ("done" if k in last_stats.get("durations", {}) else "skipped" if last else "idle",
                                         stage_stat(k, last_stats)) for k, _, _ in STAGES}), unsafe_allow_html=True)

    # ---------------- run controls
    cfg = load_config()
    style.section("Run", "fetches new data and processes anything not yet analysed")
    c1, c2, c3 = st.columns([1.1, 2.2, 1], gap="medium", vertical_alignment="bottom")
    with c1:
        fetch_news = st.checkbox("Fetch live news", value=True)
        fetch_prices = st.checkbox("Fetch prices", value=True)
    with c2:
        names = {c["id"]: c["name"] for c in cfg["companies"]}
        chosen = st.multiselect("Companies", list(names), default=list(names), format_func=names.get)
    with c3:
        go = st.button("Run pipeline", type="primary", width="stretch", disabled=not chosen)
    style.note("A full run takes about 1–2 minutes. Keep this page open and don't click other controls "
               "while it runs, or Streamlit will stop it part-way (anything already saved is kept).")

    style.section("Log", "live output" if go else (f"run #{last['run_id']}" if last else ""))
    log_ph = st.empty()

    if go:
        from src.pipeline import run

        state = {k: ("idle", "waiting") for k, _, _ in STAGES}
        lines: list[str] = []

        def on_stage(stage, status, detail):
            state[stage] = (status, detail if status != "running" else "running…")
            stage_ph.markdown(render_stages(state), unsafe_allow_html=True)

        def log(msg):
            stamp = datetime.now().strftime("%H:%M:%S")
            for part in str(msg).split("\n"):
                lines.append(f"{stamp}  {part}" if part.strip() else "")
            log_ph.markdown(render_log(lines[-400:]), unsafe_allow_html=True)

        stage_ph.markdown(render_stages(state), unsafe_allow_html=True)
        try:
            stats = run(skip_news=not fetch_news, skip_prices=not fetch_prices, company_ids=chosen,
                        trigger="dashboard", log=log, on_stage=on_stage)
            st.session_state["pipeline_flash"] = (
                f"Run finished: {stats.get('new', 0)} new articles, {stats.get('sentiment_new', 0)} scored, "
                f"{stats.get('near_duplicates', 0)} repeated stories marked.")
        except Exception as ex:  # noqa: BLE001
            st.session_state["pipeline_flash"] = f"Run failed: {ex}"
        ctx.reload()
        st.rerun()
    else:
        log_ph.markdown(render_log(last_stats.get("log", ["(this run was recorded before logs were saved)"])
                                   if last else ["no runs yet: press Run pipeline"]), unsafe_allow_html=True)

    render_backfill()
    render_model_tools(ctx)

    if not last:
        return

    # ---------------- last run breakdown
    left, right = st.columns(2, gap="large")
    with left:
        style.section("Last run: headline funnel")
        if "raw" in last_stats:
            steps = [("fetched", last_stats["raw"]), ("after exact-copy removal", last_stats["prepared"]),
                     ("new to database", last_stats["new"])]
            st.plotly_chart(charts.funnel(steps), width="stretch", theme=None, config=PLOT_CONFIG)
            style.note(f"{last_stats.get('noise', 0)} of the cleaned headlines were flagged as price pages.")
        else:
            style.note("News collection was skipped in this run.")
    with right:
        style.section("Last run: time per step")
        st.plotly_chart(charts.step_durations(last_stats.get("durations", {})), width="stretch",
                        theme=None, config=PLOT_CONFIG)

    per = last_stats.get("per_company", {})
    if per:
        style.section("Last run: per company")
        names = {c["id"]: c["name"] for c in cfg["companies"]}
        st.dataframe(pd.DataFrame([{"Company": names.get(k, k), "Raw headlines": v.get("raw"),
                                    "Repeats marked": v.get("near_duplicates"), "Price days": v.get("price_days")}
                                   for k, v in per.items()]), hide_index=True, width="stretch")

    # ---------------- history
    style.section("Run history", f"{len(runs)} most recent")
    hist = pd.DataFrame({
        "Run": runs["run_id"],
        "Started IST": runs["started_at"].apply(ist),
        "Took": [f"{(f - s).total_seconds():.0f}s" if pd.notna(f) and pd.notna(s) else "—"
                 for s, f in zip(runs["started_at"], runs["finished_at"])],
        "From": runs["trigger"],
        "Status": runs["status"],
        "Fetched": runs["stats"].apply(lambda s: s.get("raw")),
        "New": runs["stats"].apply(lambda s: s.get("new")),
        "Repeats": runs["stats"].apply(lambda s: s.get("near_duplicates")),
        "Scored": runs["stats"].apply(lambda s: s.get("sentiment_new")),
        "Price rows": runs["stats"].apply(lambda s: s.get("price_rows")),
    })
    st.dataframe(hist, hide_index=True, width="stretch")
