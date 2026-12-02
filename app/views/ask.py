"""Ask view: RAG chatbot over news headlines and company documents, with numbered citations."""

import streamlit as st

from app.components import style
from src.utils import llm


@st.cache_resource(show_spinner="Loading search index…")
def bot():
    from src.rag.chatbot import Chatbot
    return Chatbot()


EXAMPLES = ["What are the main concerns about Tata Motors right now?",
            "Summarise the latest earnings news about Infosys.",
            "What leadership changes have happened at HDFC Bank?",
            "Compare recent news about TCS and Infosys."]


def render_sources(res: dict) -> str:
    out = []
    for n, h in enumerate(res["sources"], 1):
        link = f' <a href="{style.esc(h["url"])}" target="_blank">open</a>' if h["url"] else ""
        meta = " · ".join(x for x in [h["company"], h["date"], h["source"], h["sentiment"], h["event"]] if x)
        out.append(f'<div class="src {"cited" if n in res["cited"] else ""}"><b>[{n}]</b>{style.esc(h["title"])}'
                   f' <span class="narr-meta">· {style.esc(meta)} · score {h["score"]:.2f}</span>{link}</div>')
    return "".join(out)


def render(ctx):
    style.page_head("Retrieval-augmented answers", "Ask", [llm.model_name() if llm.available() else "no LLM key",
                                                           "answers only from retrieved sources"])
    if not llm.available():
        style.note("Add GROQ_API_KEY or GEMINI_API_KEY to the .env file to use the chatbot.")
        return

    names = ctx.companies.set_index("company_id")["company_name"].to_dict()
    c1, c2, c3 = st.columns([2, 1, 1])
    scope = c1.selectbox("Search in", ["auto"] + list(names),
                         format_func=lambda c: "Companies named in the question" if c == "auto" else names[c])
    k = c2.slider("Sources", 4, 15, 8)
    check = c3.toggle("Verify sentences", value=False)

    hist = st.session_state.setdefault("chat", [])
    st.markdown('<div class="note">Try: ' + " · ".join(style.esc(e) for e in EXAMPLES) + "</div>", unsafe_allow_html=True)

    for item in hist:
        st.markdown(f'<div class="msg q"><div class="who">Question</div><div class="body">{style.esc(item["q"])}</div></div>',
                    unsafe_allow_html=True)
        res = item["res"]
        verdict = ""
        if item.get("check"):
            bad = [s for s in item["check"] if s.get("supported") is False]
            verdict = (f'<div class="narr-meta" style="margin-top:8px;color:var(--neg)">{len(bad)} sentence(s) not supported: '
                       + " | ".join(style.esc(s["sentence"][:90]) for s in bad) + "</div>") if bad else \
                      '<div class="narr-meta" style="margin-top:8px;color:var(--pos)">every sentence supported by its sources</div>'
        st.markdown(f'<div class="msg a"><div class="who">Answer · {style.esc(res["model"])}</div>'
                    f'<div class="body">{style.esc(res["answer"])}</div>{verdict}</div>', unsafe_allow_html=True)
        if res["sources"]:
            with st.expander(f"Sources ({len(res['cited'])} cited of {len(res['sources'])} retrieved)"):
                st.markdown(render_sources(res), unsafe_allow_html=True)

    q = st.chat_input("Ask about the tracked companies…")
    if q:
        with st.spinner("Searching and writing the answer…"):
            try:
                b = bot()
                res = b.answer(q, k=k, company_ids=None if scope == "auto" else [scope])
                item = {"q": q, "res": res}
                if check:
                    item["check"] = b.check_faithfulness(res)
            except Exception as ex:  # noqa: BLE001
                item = {"q": q, "res": {"answer": f"Error: {ex}", "sources": [], "cited": [], "model": "", "not_found": True}}
        hist.append(item)
        st.rerun()
    if hist and st.button("Clear conversation"):
        st.session_state["chat"] = []
        st.rerun()
