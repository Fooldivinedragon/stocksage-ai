"""StockSage dashboard.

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

from app.components import style  # noqa: E402
from app.views import ask, compare, data, impact, label, narratives, news, overview, pipeline  # noqa: E402
from app.views.context import Context  # noqa: E402
from src.database import repository as repo  # noqa: E402
from src.database.models import db_path, get_connection, init_db  # noqa: E402

st.set_page_config(page_title="StockSage", layout="wide", initial_sidebar_state="expanded")
style.apply()


@st.cache_data(ttl=300, show_spinner=False)
def load_all():
    conn = get_connection()
    init_db(conn)  # adds any new tables to an older database
    companies = repo.load_companies(conn)
    articles = repo.load_articles_with_sentiment(conn)
    prices = {t: repo.load_prices(conn, t) for t in companies["ticker"]}
    runs = repo.load_runs(conn, limit=1)
    conn.close()
    articles["published_ist"] = (articles["published_at"] + pd.Timedelta(hours=5, minutes=30)).dt.tz_localize(None)
    last_run = runs.iloc[0].to_dict() if len(runs) else None
    return companies, articles, prices, last_run


VIEWS = {"Overview": overview, "News": news, "Narratives": narratives, "Impact": impact, "Ask": ask,
         "Compare": compare, "Label": label, "Pipeline": pipeline, "Data": data}

db_exists = db_path().exists()
if db_exists:
    companies, articles, prices, last_run = load_all()
else:
    companies, articles, prices, last_run = pd.DataFrame(), pd.DataFrame(), {}, None
empty = articles.empty


def company_label(cid: str) -> str:
    """'RELIANCE    1,339.70  +0.8%' with the day's change coloured."""
    row = companies.set_index("company_id").loc[cid]
    p = prices.get(row["ticker"], pd.DataFrame())
    short = row["ticker"].split(".")[0]
    if len(p) >= 2:
        last, prev = p["close"].iloc[-1], p["close"].iloc[-2]
        chg = last / prev - 1
        colour = "green" if chg > 0 else "red" if chg < 0 else "gray"
        return f"{short:<10}{last:>10,.2f}  :{colour}[{chg:+.1%}]"
    return f"{short:<10}{'—':>10}"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-name">Stock<b>Sage</b></span>'
                '<span class="brand-sub">NSE news intelligence</span></div>', unsafe_allow_html=True)

    st.markdown('<div class="side-label">View</div>', unsafe_allow_html=True)
    with st.container(key="nav"):
        default_view = "Pipeline" if empty else "Overview"
        view = st.radio("View", list(VIEWS), index=list(VIEWS).index(default_view), label_visibility="collapsed")

    company_id, start, end = None, None, None
    hide_dups, hide_noise = True, True

    if not empty and view in ("Overview", "News", "Narratives"):
        st.markdown('<div class="side-label">Company · last close · day</div>', unsafe_allow_html=True)
        with st.container(key="company_nav"):
            company_id = st.radio("Company", companies["company_id"].tolist(), format_func=company_label,
                                  label_visibility="collapsed")

    if not empty and view in ("Overview", "News", "Narratives", "Compare"):
        st.markdown('<div class="side-label">Filters</div>', unsafe_allow_html=True)
        newest = articles["market_date"].max().date()
        oldest = articles["market_date"].min().date()
        default_start = max(oldest, newest - timedelta(days=365))
        picked = st.date_input("News dates", value=(default_start, newest), min_value=oldest, max_value=newest,
                               format="DD/MM/YYYY")
        start, end = picked if isinstance(picked, tuple) and len(picked) == 2 else (default_start, newest)
        hide_dups = st.toggle("Hide repeated stories", value=True)
        hide_noise = st.toggle("Hide price pages", value=True)

    # data status footer
    if db_exists and last_run:
        when = last_run["finished_at"] or last_run["started_at"]
        when_ist = (when + pd.Timedelta(hours=5, minutes=30)).strftime("%d %b %H:%M") if pd.notna(when) else "—"
        status = f'last run <span>#{last_run["run_id"]} {last_run["status"]}</span><br>at <span>{when_ist} IST</span>'
    else:
        status = "no pipeline runs recorded yet"
    n_art = 0 if empty else len(articles)
    st.markdown(f'<div class="side-foot">{status}<br>articles <span>{n_art:,}</span> · companies '
                f'<span>{len(companies)}</span><br><br>Sentiment is the tone of news,<br>not a price forecast.</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- dispatch
if empty and view not in ("Pipeline", "Data", "Label"):
    style.page_head("No data", "Run the pipeline first")
    style.note("The database is empty. Open the Pipeline view and run it to collect news and prices.")
    st.stop()

ctx = Context(companies=companies, articles=articles, prices=prices, company_id=company_id,
              start=start, end=end, hide_dups=hide_dups, hide_noise=hide_noise, reload=load_all.clear)
VIEWS[view].render(ctx)
