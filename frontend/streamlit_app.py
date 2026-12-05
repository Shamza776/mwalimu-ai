"""Mwalimu AI - KCSE Chemistry tutor (Streamlit chat UI).

Two modes:
  * API mode: if MWALIMU_API_URL is set (e.g. http://127.0.0.1:8000), questions
    go to the FastAPI backend's POST /ask and topics come from GET /topics.
  * In-process mode (default): imports the tutor directly, loaded once with
    st.cache_resource, so the app can be deployed on its own.

Run from the project root:
    .venv/bin/streamlit run frontend/streamlit_app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parents[1]
API_URL = (os.getenv("MWALIMU_API_URL") or "").rstrip("/")

st.set_page_config(page_title="Mwalimu AI - Chemistry", page_icon="⚗️", layout="centered")


# --- Back ends ---------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the chemistry notes (first time takes a minute)...")
def load_local():
    sys.path.insert(0, str(BASE / "scripts"))
    import rag_tutor
    import search_chemistry
    from chemistry_topics import load_topics, topic_titles

    search_chemistry.get_model()
    search_chemistry.get_collection()
    search_chemistry.get_bm25()
    topics = load_topics()
    titles = topic_titles(topics)
    return rag_tutor, rag_tutor.get_llms(), topics, titles


@st.cache_data(ttl=3600, show_spinner=False)
def api_topics():
    import requests
    r = requests.get(f"{API_URL}/topics", timeout=30)
    r.raise_for_status()
    return r.json()


def get_topics():
    if API_URL:
        return api_topics()
    return load_local()[2]


def ask(question, form, topic_id):
    """-> {answer, sources[{heading, form, topic, score, chunk_id}], model, latency_ms, refused}"""
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/ask", timeout=300,
                          json={"question": question, "form": form, "topic_id": topic_id})
        if r.status_code == 503:
            raise RuntimeError(r.json().get("detail", "service busy"))
        r.raise_for_status()
        return r.json()
    rag_tutor, llms, _, titles = load_local()
    res = rag_tutor.ask(question, form=form, topic_id=topic_id, llms=llms)
    return {
        "answer": res["answer"], "model": res["model"], "refused": res["refused"],
        "figures": res.get("figures") or [],
        "matched_figures": [local_figure(i) for i in res.get("matched_figures") or []],
        "latency_ms": int(res["seconds"] * 1000),
        "sources": [{"chunk_id": d.metadata["chunk_id"], "form": d.metadata["form"],
                     "topic": titles.get(d.metadata.get("topic_id")),
                     "heading": d.metadata["heading_path"], "score": d.metadata["score"],
                     "low_confidence_answer": d.metadata["has_low_confidence_answer"],
                     "image_ids": d.metadata.get("image_ids") or []}
                    for d in res["docs"]],
    }


def local_figure(image_id):
    sys.path.insert(0, str(BASE / "scripts"))
    from chemistry_notes import get_figure
    f = get_figure(image_id) or {}
    return {"image_id": image_id, "chunk_id": f.get("chunk_id"),
            "heading": f.get("heading_path") or "", "caption": f.get("caption")}


def get_note(chunk_id):
    """Full source note (dict) or None, via the API or the local chunks file."""
    if API_URL:
        import requests
        r = requests.get(f"{API_URL}/notes/{chunk_id}", timeout=30)
        return r.json() if r.status_code == 200 else None
    sys.path.insert(0, str(BASE / "scripts"))
    from chemistry_notes import get_note as local_get_note
    return local_get_note(chunk_id)


@st.cache_data(show_spinner=False, max_entries=500)
def image_bytes(image_id):
    """PNG bytes of a booklet figure, or None."""
    if API_URL:
        import requests
        r = requests.get(f"{API_URL}/images/{image_id}.png", timeout=30)
        return r.content if r.status_code == 200 else None
    path = BASE / "data" / "processed" / "chemistry" / "images" / f"{image_id}.png"
    return path.read_bytes() if path.exists() else None


def show_figures(image_ids, width=None, caption_prefix="Figure"):
    shown = [(i, image_bytes(i)) for i in image_ids]
    shown = [(i, b) for i, b in shown if b]
    if not shown:
        return
    cols = st.columns(min(len(shown), 3))
    for k, (i, b) in enumerate(shown):
        cols[k % len(cols)].image(b, caption=f"{caption_prefix} {i}", width=width or "stretch")


def note_link(chunk_id, label):
    """HTML link that opens the note view in a new tab (the chat stays open)."""
    import html
    return (f'<a href="?note={html.escape(chunk_id)}" target="_blank" '
            f'rel="noopener">{html.escape(label)}</a>')


def note_markdown(text):
    """Chunk text -> markdown: table rows get a header separator, other lines
    become separate paragraphs, and a leading # is escaped."""
    out, in_table = [], False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|") and line.endswith("|"):
            if not in_table:
                out.append("")
                out.append(line)
                out.append("|" + "---|" * max(line.count("|") - 1, 1))
                in_table = True
            else:
                out.append(line)
            continue
        if in_table:
            out.append("")
            in_table = False
        out.append(("\\" + line if line.startswith("#") else line) + "\n")
    return "\n".join(out)


def show_note_view(chunk_id):
    note = get_note(chunk_id)
    st.markdown('<a href="./" target="_self">← Back to chat / Rudi kwenye mazungumzo</a>',
                unsafe_allow_html=True)
    if not note:
        st.error(f"Note not found: {chunk_id}")
        return
    st.caption(" › ".join(note["breadcrumb"]))
    st.subheader(note["breadcrumb"][-1])
    st.caption(f"Form {note['form']} · {note['kind']} · {note['chunk_id']}")
    if note.get("has_low_confidence_answer"):
        st.warning("An answer in this note was matched with low confidence; check it "
                   "with your teacher.")
    st.markdown(note_markdown(note["text"]))
    if note.get("image_ids"):
        st.markdown("**Figures from this note / Michoro ya notes hii**")
        show_figures(note["image_ids"])
    cols = st.columns(2)
    if note.get("prev_chunk_id"):
        cols[0].markdown(f'<a href="?note={note["prev_chunk_id"]}" target="_self">'
                         f'← Previous note</a>', unsafe_allow_html=True)
    if note.get("next_chunk_id"):
        cols[1].markdown(f'<div style="text-align:right"><a href="?note='
                         f'{note["next_chunk_id"]}" target="_self">Next note →</a></div>',
                         unsafe_allow_html=True)


def friendly_error(e):
    text = str(e)
    if "429" in text or "rate" in text.lower() or "busy" in text.lower():
        return ("The free AI model is busy right now (rate limit). Please wait a minute "
                "and ask again. / Huduma ina shughuli nyingi sasa hivi; tafadhali subiri "
                "dakika moja kisha uulize tena.")
    return f"Sorry, something went wrong: {type(e).__name__}. Please try again."


# --- Note view (opened from a source link: ?note=<chunk_id>) -----------------

if st.query_params.get("note"):
    show_note_view(st.query_params["note"])
    st.stop()

# --- Sidebar -----------------------------------------------------------------

with st.sidebar:
    st.header("⚗️ Mwalimu AI")
    form_label = st.selectbox("Form / Kidato", ["All forms", "Form 1", "Form 2", "Form 3", "Form 4"])
    form = None if form_label == "All forms" else int(form_label[-1])

    topic_id = None
    try:
        forms = get_topics()["forms"]
        options = {"All topics": None}
        for f in forms:
            if form is None or f["form"] == form:
                for t in f["topics"]:
                    options[f"F{f['form']}: {t['title'].title()}"] = t["topic_id"]
        topic_id = options[st.selectbox("Topic / Mada (optional)", list(options))]
    except Exception as e:  # noqa: BLE001
        st.caption(f"Topics unavailable ({type(e).__name__})")

    st.caption("Mode: " + (f"API ({API_URL})" if API_URL else "in-process"))
    if st.button("Clear chat / Futa mazungumzo"):
        st.session_state.messages = []
        st.rerun()

# --- Intro -------------------------------------------------------------------

st.title("Mwalimu AI · KCSE Chemistry")
st.markdown(
    "Ask any **Form 1-4 Chemistry** question (8-4-4 / KCSE). Answers come only from "
    "the class notes, with the sources shown.  \n"
    "*Uliza swali lolote la **Kemia ya Kidato cha 1-4**. Majibu yanatoka kwenye notes "
    "za darasa pekee, pamoja na vyanzo vyake.*"
)
with st.expander("Example questions / Mifano ya maswali"):
    st.markdown(
        "- 🇬🇧 *Describe the fountain experiment for ammonia.*\n"
        "- 🇰🇪 *Eleza sheria ya Boyle kuhusu ujazo na shinikizo la gesi.*\n"
        "- 🗣️ *Rate ya reaction inaongezeka aje ukiongeza temperature?*\n"
        "- 🗣️ *Hydrogen huwa inatest aje, ile pop sound ni gani?*"
    )

# --- Chat --------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_matched_figures(figs):
    """Figures that match a request for a diagram, shown large above the sources."""
    st.markdown("**📐 Diagram from your notes / Mchoro kutoka kwenye notes**")
    for f in figs[:3]:
        b = image_bytes(f["image_id"])
        if not b:
            continue
        st.image(b, width="stretch")
        where = f["heading"].split(" > ")[-1] if f.get("heading") else ""
        caption = f.get("caption") or where
        link = note_link(f["chunk_id"], "open the note / fungua notes") if f.get("chunk_id") else ""
        st.markdown(f"<small>{html_escape(caption)} · {f['image_id']} · {link}</small>",
                    unsafe_allow_html=True)


def html_escape(text):
    import html
    return html.escape(text or "")


def show_sources(msg):
    matched = msg.get("matched_figures") or []
    if matched:
        show_matched_figures(matched)
    shown = {f["image_id"] for f in matched[:3]}
    cited = [i for i in msg.get("figures") or [] if i not in shown]
    if cited:  # figures the answer refers to ("see [Figure img_...]")
        show_figures(cited)
    sources = msg.get("sources") or []
    if not sources:
        return
    with st.expander(f"Sources / Vyanzo ({len(sources)})"
                     + (f" · {msg['model']} · {msg['latency_ms'] / 1000:.1f}s"
                        if msg.get("model") else "")):
        st.caption("Click a source to read the full note (opens a new tab). / "
                   "Bofya chanzo kusoma notes kamili.")
        for s in sources:
            flag = " ⚠️ low-confidence answer" if s.get("low_confidence_answer") else ""
            st.markdown(f"- <b>{note_link(s['chunk_id'], s['heading'])}</b><br>"
                        f"Form {s['form']} · {(s.get('topic') or '-').title()} · "
                        f"score {s['score']:.3f}{flag}", unsafe_allow_html=True)
            if s.get("image_ids"):
                show_figures(s["image_ids"][:3], width=160)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg)

question = st.chat_input("Ask a chemistry question / Uliza swali la kemia")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Mwalimu is thinking... / Mwalimu anafikiria..."):
            try:
                res = ask(question, form, topic_id)
                msg = {"role": "assistant", "content": res["answer"], **res}
            except Exception as e:  # noqa: BLE001
                msg = {"role": "assistant", "content": friendly_error(e)}
        st.markdown(msg["content"])
        show_sources(msg)
    st.session_state.messages.append(msg)
