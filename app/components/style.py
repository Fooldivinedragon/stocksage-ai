"""Page styling and small HTML building blocks for the dashboard."""

import html

import streamlit as st

POS, NEG, NEU = "#3fb67a", "#e5534b", "#6b7280"
ACCENT = "#d9a441"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --bg: #0a0a0a; --panel: #101010; --line: #1f1f1f; --line2: #2a2a2a;
  --text: #e4e4e4; --muted: #8b8b8b; --dim: #5c5c5c;
  --accent: #d9a441; --pos: #3fb67a; --neg: #e5534b; --neu: #6b7280;
  --sans: 'IBM Plex Sans', system-ui, sans-serif; --mono: 'IBM Plex Mono', ui-monospace, monospace;
}
.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp li, .stApp h1, .stApp h2, .stApp h3 {
  font-family: var(--sans);
}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1380px; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebarContent"] { padding-top: 0; }
.brand { padding: 22px 0 18px 0; border-bottom: 1px solid var(--line); margin-bottom: 14px; }
.brand-name { font-family: var(--mono); font-size: 19px; font-weight: 500; letter-spacing: 0.02em; color: var(--text); }
.brand-name b { color: var(--accent); font-weight: 500; }
.brand-sub { display: block; margin-top: 4px; font-size: 11.5px; color: var(--dim); letter-spacing: 0.04em; }
.side-label { font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--dim); margin: 18px 0 6px 0; }
.side-foot { margin-top: 22px; padding-top: 12px; border-top: 1px solid var(--line);
  font-family: var(--mono); font-size: 11px; color: var(--dim); line-height: 1.7; }
.side-foot span { color: var(--muted); }

/* radio groups used as navigation lists */
.st-key-nav div[role="radiogroup"], .st-key-company_nav div[role="radiogroup"] { gap: 0; }
.st-key-nav [role="radiogroup"] > div, .st-key-company_nav [role="radiogroup"] > div { width: 100%; margin: 0; }
.st-key-nav label[data-testid="stRadioOption"], .st-key-company_nav label[data-testid="stRadioOption"] {
  margin: 0; padding: 7px 10px; width: 100%; border-left: 2px solid transparent; cursor: pointer;
}
.st-key-nav label[data-testid="stRadioOption"] > div > div:first-child,
.st-key-company_nav label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
.st-key-nav label[data-testid="stRadioOption"]:hover,
.st-key-company_nav label[data-testid="stRadioOption"]:hover { background: #131313; }
.st-key-nav label[data-testid="stRadioOption"][data-selected="true"],
.st-key-company_nav label[data-testid="stRadioOption"][data-selected="true"] {
  border-left-color: var(--accent); background: #151515;
}
.st-key-nav label p { font-size: 14px; color: var(--muted); }
.st-key-nav label[data-selected="true"] p { color: var(--text); }
.st-key-company_nav label p { font-family: var(--mono); font-size: 12.5px; white-space: pre; color: var(--muted); }
.st-key-company_nav label[data-selected="true"] p { color: var(--text); }

/* ---------- page header ---------- */
.page-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
  border-bottom: 1px solid var(--line); padding-bottom: 14px; margin-bottom: 18px; }
.eyebrow { font-family: var(--mono); font-size: 11.5px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--dim); }
.page-title { font-size: 30px; font-weight: 600; letter-spacing: -0.01em; color: var(--text); margin-top: 4px; line-height: 1.15; }
.page-meta { font-family: var(--mono); font-size: 12px; color: var(--muted); text-align: right; line-height: 1.6; }

/* ---------- KPI strip ---------- */
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); border: 1px solid var(--line);
  margin-bottom: 26px; }
.kpi { padding: 14px 16px; border-right: 1px solid var(--line); }
.kpi:last-child { border-right: none; }
.k-label { font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--dim); }
.k-val { font-family: var(--mono); font-size: 24px; color: var(--text); margin-top: 6px; }
.k-sub { font-family: var(--mono); font-size: 11.5px; color: var(--muted); margin-top: 2px; }
.up { color: var(--pos) !important; } .down { color: var(--neg) !important; } .flat { color: var(--neu) !important; }

/* ---------- sections ---------- */
.section { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid var(--line);
  padding-bottom: 6px; margin: 8px 0 10px 0; }
.section-title { font-size: 13px; font-weight: 600; letter-spacing: 0.02em; color: var(--text); }
.section-note { font-family: var(--mono); font-size: 11px; color: var(--dim); }
.note { font-size: 12.5px; color: var(--muted); line-height: 1.55; margin: 4px 0 18px 0; max-width: 900px; }

/* ---------- pipeline ---------- */
.stages { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
  border-top: 1px solid var(--line); border-left: 1px solid var(--line); margin-bottom: 20px; }
.stage { padding: 12px 14px; border-right: 1px solid var(--line); border-bottom: 1px solid var(--line);
  min-height: 92px; position: relative; }
.stage .s-num { font-family: var(--mono); font-size: 10.5px; color: var(--dim); letter-spacing: 0.1em; }
.stage .s-name { font-size: 13.5px; font-weight: 600; margin-top: 4px; color: var(--text); }
.stage .s-desc { font-size: 11.5px; color: var(--dim); margin-top: 2px; line-height: 1.35; }
.stage .s-stat { font-family: var(--mono); font-size: 12px; color: var(--muted); margin-top: 8px; }
.stage.running { background: #15130d; } .stage.running .s-stat { color: var(--accent); }
.stage.done .s-stat { color: var(--pos); } .stage.failed .s-stat { color: var(--neg); }
.stage.skipped { opacity: 0.45; }
.stage::before { content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px; background: transparent; }
.stage.running::before { background: var(--accent); } .stage.done::before { background: var(--pos); }
.stage.failed::before { background: var(--neg); }
.log { font-family: var(--mono); font-size: 12px; line-height: 1.6; color: #b5b5b5; background: #070707;
  border: 1px solid var(--line); padding: 12px 14px; max-height: 380px; overflow-y: auto; white-space: pre-wrap; }
.log .t { color: var(--dim); } .log .h { color: var(--accent); } .log .e { color: var(--neg); }

/* ---------- article trace ---------- */
.trace { border: 1px solid var(--line); }
.trace-row { display: grid; grid-template-columns: 170px 1fr; border-bottom: 1px solid var(--line); }
.trace-row:last-child { border-bottom: none; }
.trace-key { font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--dim);
  padding: 10px 12px; border-right: 1px solid var(--line); background: #0d0d0d; }
.trace-val { padding: 10px 14px; font-size: 13.5px; color: var(--text); line-height: 1.5; overflow-wrap: anywhere; min-width: 0; }
.trace-val .m { font-family: var(--mono); font-size: 12.5px; color: var(--muted); }
.chip { display: inline-block; font-family: var(--mono); font-size: 11.5px; border: 1px solid var(--line2);
  padding: 1px 7px; margin: 2px 4px 2px 0; color: #cfcfcf; }
.chip i { font-style: normal; color: var(--dim); margin-left: 4px; }
.bar { height: 6px; background: #1a1a1a; margin: 4px 0 8px 0; width: 260px; }
.bar > div { height: 6px; }

/* tables / widgets */
.stApp [data-tag] { background: #1b1b1b !important; border: 1px solid var(--line2); color: #d0d0d0 !important; }
.stApp [data-tag] span { color: #d0d0d0 !important; font-family: var(--mono); font-size: 12px; }
.stApp [data-tag] svg { fill: var(--dim) !important; color: var(--dim) !important; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); }
.stButton > button { font-family: var(--mono); font-size: 12.5px; letter-spacing: 0.04em; }
/* chat */
.msg { border: 1px solid var(--line); padding: 12px 16px; margin-bottom: 10px; }
.msg.q { background: #0f0f0f; border-left: 2px solid var(--dim); }
.msg.a { border-left: 2px solid var(--accent); }
.msg .who { font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--dim); margin-bottom: 6px; }
.msg .body { font-size: 14.5px; line-height: 1.6; color: var(--text); }
.src { font-size: 12.5px; color: var(--muted); line-height: 1.5; padding: 4px 0; border-top: 1px dashed var(--line); }
.src b { font-family: var(--mono); color: var(--accent); font-weight: 500; margin-right: 6px; }
.src a { color: var(--muted); }
.src.cited { color: #cfcfcf; }
/* narratives */
.narr { border: 1px solid var(--line); padding: 14px 16px; margin-bottom: 12px; }
.narr-top { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.narr-title { font-size: 15.5px; font-weight: 600; color: var(--text); }
.narr-meta { font-family: var(--mono); font-size: 11.5px; color: var(--dim); }
.narr-body { font-size: 13.5px; color: #c9c9c9; line-height: 1.6; margin: 8px 0; }
.tag { display: inline-block; font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 1px 6px; border: 1px solid var(--line2); color: var(--muted); margin-right: 6px; }
.tag.emerging { color: var(--accent); border-color: #5a4720; } .tag.active { color: var(--pos); border-color: #1f4a33; }
.stat-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 14px; }
.stat-table th { font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--dim);
  text-align: left; font-weight: 400; padding: 6px 8px; border-bottom: 1px solid var(--line); }
.stat-table td { padding: 7px 8px; border-bottom: 1px solid var(--line); font-family: var(--mono); color: #d0d0d0; }
.stat-table td:first-child { font-family: var(--sans); color: var(--text); }
.stat-table tr.best td { color: var(--accent); }
@media (max-width: 900px) { .stages { grid-template-columns: repeat(2, 1fr); } .trace-row { grid-template-columns: 1fr; } }
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def page_head(eyebrow: str, title: str, meta_lines: list[str] | None = None):
    meta = "<br>".join(esc(m) for m in (meta_lines or []))
    st.markdown(f'<div class="page-head"><div><div class="eyebrow">{esc(eyebrow)}</div>'
                f'<div class="page-title">{esc(title)}</div></div><div class="page-meta">{meta}</div></div>',
                unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str, str]]):
    """items: (label, value, sub, css class for sub: up/down/flat/'')."""
    cells = "".join(f'<div class="kpi"><div class="k-label">{esc(l)}</div><div class="k-val">{esc(v)}</div>'
                    f'<div class="k-sub {c}">{esc(s)}</div></div>' for l, v, s, c in items)
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


def section(title: str, note: str = ""):
    st.markdown(f'<div class="section"><span class="section-title">{esc(title)}</span>'
                f'<span class="section-note">{esc(note)}</span></div>', unsafe_allow_html=True)


def note(text: str):
    st.markdown(f'<div class="note">{esc(text)}</div>', unsafe_allow_html=True)


def trend_class(v: float | None) -> str:
    if v is None or abs(v) < 1e-9:
        return "flat"
    return "up" if v > 0 else "down"
