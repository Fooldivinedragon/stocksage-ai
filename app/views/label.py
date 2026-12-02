"""Label view: the team creates 'gold' labels for event types (and later novelty pairs).

An LLM suggestion is shown for speed; the human decides. Labels feed training and evaluation.
"""

import json

import pandas as pd
import streamlit as st

from app.components import style
from src.database import repository as repo
from src.database.models import get_connection, init_db
from src.nlp.event_classifier import EVENT_TYPES, LABELS, REPORT_PATH, label_name

TARGET = 800


def kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa between two labelers on the items they both labelled."""
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(a, b) if len(a) >= 10 else None


def agreement(labels: pd.DataFrame) -> list[tuple[str, str, int, float | None]]:
    out = []
    people = sorted(labels.labeler.unique())
    for i, p in enumerate(people):
        for q in people[i + 1:]:
            a = labels[labels.labeler == p].set_index("item_id").label
            b = labels[labels.labeler == q].set_index("item_id").label
            common = a.index.intersection(b.index)
            out.append((p, q, len(common), kappa(a[common].tolist(), b[common].tolist())))
    return out


def render(ctx):
    conn = get_connection()
    init_db(conn)
    style.page_head("Training data", "Label", ["human labels are the gold standard",
                                               "used to train and evaluate the event classifier"])

    c1, c2 = st.columns([1, 3])
    who = c1.text_input("Your name", value=st.session_state.get("labeler", ""), placeholder="e.g. akshat")
    st.session_state["labeler"] = who.strip().lower()
    c2.markdown('<div class="note" style="margin-top:28px">Each member labels under their own name. '
                'Everyone gets the same headlines first, so the overlap can be used to measure agreement '
                '(Cohen\'s kappa) for the report.</div>', unsafe_allow_html=True)

    labels = repo.load_labels(conn, "event")
    labels = labels[labels.label != "skip"]
    mine = labels[labels.labeler == st.session_state["labeler"]] if who else labels.iloc[0:0]
    n_sugg = conn.execute("SELECT COUNT(*) FROM label_suggestions WHERE task='event'").fetchone()[0]
    style.kpis([
        ("Labelled (all)", f"{labels.item_id.nunique()}", f"target {TARGET}", ""),
        ("By you", f"{len(mine)}", "event labels", ""),
        ("Labelers", f"{labels.labeler.nunique()}", "team members", ""),
        ("AI suggestions", f"{n_sugg:,}", "silver labels available", ""),
    ])

    if not who:
        style.note("Enter your name to start labelling.")
    else:
        item = repo.next_event_items(conn, st.session_state["labeler"])
        if item.empty:
            style.note("Nothing left to label. Run the AI suggestions or collect more news.")
        else:
            r = item.iloc[0]
            when = pd.to_datetime(r.published_at, utc=True, errors="coerce")
            style.section("Headline", f"{r.company_name} · {r.source or 'unknown'} · "
                          f"{when:%d %b %Y}" if pd.notna(when) else r.company_name)
            st.markdown(f'<div style="font-size:21px;line-height:1.4;margin:6px 0 14px 0">{style.esc(r.title)}</div>',
                        unsafe_allow_html=True)
            hint = r.suggestion or r.model_label
            if hint:
                src = "AI suggestion" if r.suggestion else "classifier guess"
                st.markdown(f'<div class="note">{src}: <b style="color:var(--accent)">{label_name(hint)}</b> '
                            f'(highlighted). Pick the event the headline mainly reports.</div>', unsafe_allow_html=True)

            cols = st.columns(4)
            for i, key in enumerate(LABELS):
                name, desc, _ = EVENT_TYPES[key]
                if cols[i % 4].button(name, key=f"lab_{key}", help=desc, width="stretch",
                                      type="primary" if key == hint else "secondary"):
                    repo.save_label(conn, "event", r.article_id, key, st.session_state["labeler"])
                    st.rerun()
            b1, b2, _ = st.columns([1, 1, 2])
            if b1.button("Skip (unclear)", width="stretch"):
                repo.save_label(conn, "event", r.article_id, "skip", st.session_state["labeler"])
                st.rerun()
            if b2.button("Undo last", width="stretch", disabled=mine.empty):
                repo.delete_last_label(conn, "event", st.session_state["labeler"])
                st.rerun()

    # ---------------- progress
    left, right = st.columns(2, gap="large")
    with left:
        style.section("Labels per event type", "all labelers")
        counts = labels.drop_duplicates("item_id", keep="first").label.value_counts()
        tbl = pd.DataFrame({"Event type": [label_name(k) for k in LABELS],
                            "Labels": [int(counts.get(k, 0)) for k in LABELS]})
        st.dataframe(tbl, hide_index=True, width="stretch", height=460,
                     column_config={"Labels": st.column_config.ProgressColumn(
                         min_value=0, max_value=max(int(tbl.Labels.max()), 1), format="%d")})
    with right:
        style.section("Agreement between labelers", "Cohen's kappa on shared items")
        pairs = agreement(labels)
        if pairs:
            st.dataframe(pd.DataFrame([{"Labeler A": a, "Labeler B": b, "Shared items": n,
                                        "Kappa": None if k is None else round(k, 3)} for a, b, n, k in pairs]),
                         hide_index=True, width="stretch")
            style.note("Kappa above 0.6 is usually called substantial agreement. Needs 10+ shared items.")
        else:
            style.note("Appears once two or more people have labelled.")

        style.section("Classifier evaluation", "latest training run")
        if REPORT_PATH.exists():
            rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            style.kpis([("Model macro-F1", f"{rep['model']['macro_f1']:.3f}", f"acc {rep['model']['accuracy']:.1%}", ""),
                        ("Zero-shot macro-F1", f"{rep['baseline_zero_shot']['macro_f1']:.3f}",
                         f"acc {rep['baseline_zero_shot']['accuracy']:.1%}", "")])
            style.note(f"Trained on {rep['trained_on']} labels (n={rep['n_train']}), evaluated on "
                       f"{rep['evaluated_on']} (n={rep['n_test']}). Retrain from the Pipeline view after labelling.")
        else:
            style.note("No trained model yet.")

    if not labels.empty:
        style.section("Export")
        st.download_button("Download labels CSV", labels.to_csv(index=False).encode("utf-8"),
                           "event_labels.csv", "text/csv")
    conn.close()
