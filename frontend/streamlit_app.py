"""Mwalimu AI - KCSE Chemistry tutor (Streamlit chat UI).

Two modes:
  * API mode: if MWALIMU_API_URL is set (e.g. http://127.0.0.1:8000), questions
    go to the FastAPI backend's POST /ask and topics come from GET /topics.
  * In-process mode (default): imports the tutor directly, loaded once with
    st.cache_resource, so the app can be deployed on its own.

Chats are saved without accounts (scripts/chat_store.py, storage/chats.sqlite):
each browser gets an anonymous id, kept in the URL (?sid=...) and in a cookie.
Picking a Form or topic shows a topic panel with starter questions, "Explain
this topic" and "Quiz me" (multiple choice, marked against the answer key).

Run from the project root:
    .venv/bin/streamlit run frontend/streamlit_app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parents[1]


def secrets_to_env():
    """Streamlit Cloud: copy the app's Secrets (OPENROUTER_API_KEY, GEMINI_API_KEY...)
    into the environment, where the tutor reads them. Locally .env is used."""
    try:
        for k, v in st.secrets.items():
            if isinstance(v, str):
                os.environ.setdefault(k, v)
    except Exception:  # noqa: BLE001 - no secrets file: nothing to copy
        pass


secrets_to_env()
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
    try:
        llms = rag_tutor.get_llms()
    except SystemExit:  # no API key set (Streamlit Cloud: add them under Secrets)
        llms = []
    return rag_tutor, llms, topics, titles


def check_keys():
    """In-process mode without any LLM key: say so on the page instead of crashing."""
    if not API_URL and not load_local()[1]:
        st.error("No AI model key is set. Add OPENROUTER_API_KEY and/or GEMINI_API_KEY in the "
                 "app's Secrets (Streamlit Cloud) or in .env (local), then reboot the app.")
        st.stop()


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


def ask(question, form, topic_id, history=None):
    """-> {answer, sources[{heading, form, topic, score, chunk_id}], model, latency_ms, refused}

    history: earlier turns [{role, content}] for follow-up questions."""
    history = [{"role": m["role"], "content": m["content"]} for m in history or []
               if m.get("role") in ("user", "assistant") and m.get("content")]
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/ask", timeout=300,
                          json={"question": question, "form": form, "topic_id": topic_id,
                                "history": history[-8:]})
        if r.status_code == 503:
            raise RuntimeError(r.json().get("detail", "service busy"))
        r.raise_for_status()
        return r.json()
    rag_tutor, llms, _, titles = load_local()
    res = rag_tutor.ask(question, form=form, topic_id=topic_id, llms=llms, history=history)
    return {
        "answer": res["answer"], "model": res["model"], "refused": res["refused"],
        "figures": res.get("figures") or [],
        "matched_figures": [local_figure(i) for i in res.get("matched_figures") or []],
        "latency_ms": int(res["seconds"] * 1000), "search_query": res.get("search_query"),
        "sources": [{"chunk_id": d.metadata["chunk_id"], "form": d.metadata["form"],
                     "topic": titles.get(d.metadata.get("topic_id")),
                     "heading": d.metadata["heading_path"], "score": d.metadata["score"],
                     "low_confidence_answer": d.metadata["has_low_confidence_answer"],
                     "image_ids": d.metadata.get("image_ids") or []}
                    for d in res["docs"]],
    }


def stream_ask(question, form, topic_id, history=None):
    """Streamed answer: (generator of text, info). After the generator ends,
    info holds the same fields as ask() (answer, sources, model, figures...)."""
    history = [{"role": m["role"], "content": m["content"]} for m in history or []
               if m.get("role") in ("user", "assistant") and m.get("content")]
    info = {}
    t = __import__("time").perf_counter()

    def api_gen():
        import json
        import requests
        with requests.post(f"{API_URL}/ask/stream", timeout=300, stream=True,
                           json={"question": question, "form": form, "topic_id": topic_id,
                                 "history": history[-8:]}) as r:
            if r.status_code == 503:
                raise RuntimeError("service busy")
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                ev = json.loads(line)
                if ev["type"] == "token":
                    yield ev["text"]
                elif ev["type"] == "meta":
                    info.update({k: v for k, v in ev.items() if k != "type"})
                elif ev["type"] == "done":
                    info.update({k: v for k, v in ev.items() if k != "type"})
                elif ev["type"] == "error":
                    raise RuntimeError(ev.get("detail") or "all LLM providers failed")

    if API_URL:
        return api_gen(), info

    rag_tutor, llms, _, titles = load_local()
    res = rag_tutor.ask_stream(question, form=form, topic_id=topic_id, llms=llms, history=history)
    info.update({
        "refused": res["refused"], "search_query": res["search_query"],
        "matched_figures": [local_figure(i) for i in res["matched_figures"]],
        "sources": [{"chunk_id": d.metadata["chunk_id"], "form": d.metadata["form"],
                     "topic": titles.get(d.metadata.get("topic_id")),
                     "heading": d.metadata["heading_path"], "score": d.metadata["score"],
                     "low_confidence_answer": d.metadata["has_low_confidence_answer"],
                     "image_ids": d.metadata.get("image_ids") or []} for d in res["docs"]]})

    def local_gen():
        parts = []
        for text in res["stream"]:
            parts.append(text)
            yield text
        answer = "".join(parts)
        info.update(answer=answer, model=res["used"].get("model"),
                    figures=rag_tutor.figures_in(answer),
                    latency_ms=int((__import__("time").perf_counter() - t) * 1000))

    return local_gen(), info


def get_guide(form, topic_id):
    """Topic panel data (topic_guide.py) or None."""
    if API_URL:
        return api_guide(form, topic_id)
    sys.path.insert(0, str(BASE / "scripts"))
    from topic_guide import guide
    return guide(form=form, topic_id=topic_id)


@st.cache_data(ttl=3600, show_spinner=False)
def api_guide(form, topic_id):
    import requests
    r = requests.get(f"{API_URL}/guide", params={"form": form, "topic_id": topic_id}, timeout=30)
    return r.json() if r.status_code == 200 else None


def make_quiz(topic_id, lang, new=False, query=None, form=None):
    """5 multiple-choice questions with the answer key (quiz.py), or raises."""
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/quiz", timeout=600,
                          json={"topic_id": topic_id, "query": query, "form": form,
                                "lang": lang, "new": new})
        if r.status_code in (422, 503):
            raise RuntimeError(r.json().get("detail", "quiz unavailable"))
        r.raise_for_status()
        return r.json()
    rag_tutor, llms, _, _ = load_local()
    import quiz
    topic_id = topic_id or quiz.resolve_topic(query, form)
    if not topic_id:
        raise RuntimeError("pick a topic for the quiz")
    return quiz.make_quiz(topic_id, lang, llms, new=new)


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


def html_escape(text):
    import html
    return html.escape(text or "")


def chat_link():
    """URL query that reopens the current chat (anonymous id + chat id)."""
    q = {k: st.query_params.get(k) for k in ("sid", "chat") if st.query_params.get(k)}
    return "./?" + "&".join(f"{k}={v}" for k, v in q.items()) if q else "./"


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
    st.markdown(f'<a href="{chat_link()}" target="_self">← Back to chat / Rudi kwenye '
                'mazungumzo</a>', unsafe_allow_html=True)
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

# --- Saved chats (no accounts) -----------------------------------------------

sys.path.insert(0, str(BASE / "scripts"))
import chat_store  # noqa: E402
from chat_memory import detect_language  # noqa: E402

COOKIE = "mwalimu_sid"


def browser_id():
    """Anonymous id of this browser: ?sid=, else the cookie, else a new one.
    It is kept in the URL and written to a cookie so a reload finds the chats."""
    sid = st.query_params.get("sid")
    if not chat_store.valid_sid(sid):
        sid = st.context.cookies.get(COOKIE)
    if not chat_store.valid_sid(sid):
        sid = chat_store.new_sid()
    if st.query_params.get("sid") != sid:
        st.query_params["sid"] = sid
    if st.session_state.get("cookie_written") != sid:
        st.html(f"<script>document.cookie = '{COOKIE}={sid}; path=/; max-age=31536000; "
                f"SameSite=Lax';</script>", unsafe_allow_javascript=True)
        st.session_state.cookie_written = sid
    return sid


SID = browser_id()
check_keys()


def open_chat(chat_id):
    st.session_state.chat_id = chat_id
    st.session_state.messages = chat_store.get_messages(SID, chat_id) if chat_id else []
    if chat_id:
        st.query_params["chat"] = chat_id
    elif "chat" in st.query_params:
        del st.query_params["chat"]


if "chat_id" not in st.session_state:
    wanted = st.query_params.get("chat")
    open_chat(wanted if wanted and chat_store.owns(SID, wanted) else None)


def save(msg):
    """Append a message to the current chat (the chat is created by its first message)."""
    if not st.session_state.chat_id:
        open_chat(chat_store.create_chat(SID))
    msg["id"] = chat_store.add_message(SID, st.session_state.chat_id, msg)
    st.session_state.messages.append(msg)


def send(text, quiz_topic=None):
    """Queue a message as if the student had typed it (starter and quiz buttons)."""
    st.session_state.pending = text
    st.session_state.pending_quiz_topic = quiz_topic


# --- Sidebar -----------------------------------------------------------------

with st.sidebar:
    st.header("⚗️ Mwalimu AI")
    if st.button("➕ New chat / Mazungumzo mapya", width="stretch"):
        open_chat(None)
        st.rerun()

    form_label = st.selectbox("Form / Kidato", ["All forms", "Form 1", "Form 2", "Form 3", "Form 4"])
    form = None if form_label == "All forms" else int(form_label[-1])

    topic_id, topic_title = None, None
    try:
        forms = get_topics()["forms"]
        options = {"All topics": None}
        for f in forms:
            if form is None or f["form"] == form:
                for t in f["topics"]:
                    options[f"F{f['form']}: {t['title'].title()}"] = t["topic_id"]
        topic_label = st.selectbox("Topic / Mada (optional)", list(options))
        topic_id = options[topic_label]
    except Exception as e:  # noqa: BLE001
        st.caption(f"Topics unavailable ({type(e).__name__})")

    st.subheader("Past chats / Mazungumzo ya awali")
    chats = chat_store.list_chats(SID)
    if not chats:
        st.caption("No saved chats yet. / Bado hakuna mazungumzo.")
    for c in chats:
        current = c["chat_id"] == st.session_state.chat_id
        if st.button(("▶ " if current else "") + (c["title"] or "(untitled)"), key="chat_" + c["chat_id"],
                     width="stretch", type="primary" if current else "secondary"):
            open_chat(c["chat_id"])
            st.rerun()
    if st.session_state.chat_id:
        if st.button("🗑 Delete this chat / Futa mazungumzo haya", width="stretch"):
            chat_store.delete_chat(SID, st.session_state.chat_id)
            open_chat(None)
            st.rerun()
    st.caption("Chats are saved on this device's link, no sign-in. Keep the page link "
               "to find them again. / Mazungumzo yanahifadhiwa bila kujisajili.")
    st.caption("Mode: " + (f"API ({API_URL})" if API_URL else "in-process"))

# --- Intro and topic panel ---------------------------------------------------

st.title("Mwalimu AI · KCSE Chemistry")
st.markdown(
    "Ask any **Form 1-4 Chemistry** question (8-4-4 / KCSE). Answers come only from "
    "the class notes, with the sources shown.  \n"
    "*Uliza swali lolote la **Kemia ya Kidato cha 1-4**. Majibu yanatoka kwenye notes "
    "za darasa pekee, pamoja na vyanzo vyake.*"
)


def last_language():
    users = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
    return detect_language(users[-1]) if users else "en"


guide = None
if form or topic_id:
    try:
        guide = get_guide(form, topic_id)
    except Exception:  # noqa: BLE001
        guide = None
if guide:
    with st.container(border=True):
        st.caption(" › ".join(guide["breadcrumb"]))
        st.markdown(f"**{guide['title']}**")
        if guide["subtopics"]:
            label = "Subtopics / Mada ndogo" if topic_id else "Topics / Mada"
            st.markdown(f"<small>{label}: " + " · ".join(html_escape(x) for x in guide["subtopics"])
                        + "</small>", unsafe_allow_html=True)
        st.markdown("<small>Try one / Jaribu moja:</small>", unsafe_allow_html=True)
        cols = st.columns(2)
        for n, starter in enumerate(guide["starters"]):
            cols[n % 2].button(starter["text"], key=f"starter_{n}", width="stretch",
                               on_click=send, args=(starter["text"],))
        if topic_id:
            lang = last_language()
            title = guide["title"]
            explain = (f"Nieleze mada ya {title} (Kidato cha {guide['form']}) hatua kwa hatua."
                       if lang == "sw" else
                       f"Explain the topic {title} (Form {guide['form']}): the main ideas, step by step.")
            b1, b2 = st.columns(2)
            b1.button("📖 Explain this topic / Nieleze mada hii", width="stretch", type="primary",
                      on_click=send, args=(explain,))
            b2.button("📝 Quiz me / Nipime", width="stretch", type="primary",
                      on_click=send, args=((f"Nipime: {title}" if lang == "sw"
                                            else f"Quiz me: {title}"), topic_id))
        else:
            st.caption("Pick a topic to get 'Explain this topic' and 'Quiz me'. / "
                       "Chagua mada ili kupata 'Nieleze mada hii' na 'Nipime'.")
elif not st.session_state.messages:
    with st.expander("Example questions / Mifano ya maswali", expanded=True):
        st.markdown(
            "- 🇬🇧 *Describe the fountain experiment for ammonia.*\n"
            "- 🇰🇪 *Eleza sheria ya Boyle kuhusu ujazo na shinikizo la gesi.*\n"
            "- 🗣️ *Rate ya reaction inaongezeka aje ukiongeza temperature?*\n"
            "- 🗣️ *Hydrogen huwa inatest aje, ile pop sound ni gani?*\n"
            "- 📝 *Quiz me on acids and bases* / *Nipime*\n\n"
            "Pick a Form or topic on the left for starter questions and a quiz. / "
            "Chagua Kidato au mada upande wa kushoto upate maswali ya kuanzia na mtihani mfupi."
        )

# --- Chat --------------------------------------------------------------------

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




import re  # noqa: E402

QUIZ_RE = re.compile(r"^\s*(?:/?quiz|nipime|nipe quiz|test me|nijaribu|niulize maswali)\b", re.I)


def mark(questions, answers):
    """Deterministic marking against the answer key."""
    results = [{"chosen": a, "correct": a == q["answer_index"]} for q, a in zip(questions, answers)]
    return {"score": sum(r["correct"] for r in results), "total": len(questions),
            "results": results}


def quiz_feedback(score, total, lang):
    ratio = score / total if total else 0
    if lang == "sw":
        return ("Hongera! Umepata yote sahihi." if ratio == 1 else
                "Kazi nzuri! Soma maelezo ya maswali uliyokosa." if ratio >= 0.6 else
                "Usikate tamaa. Soma notes za kila swali, kisha jaribu tena.")
    return ("Excellent! All correct." if ratio == 1 else
            "Good work! Read the explanations for the ones you missed." if ratio >= 0.6 else
            "Keep going. Read the notes linked to each question, then try again.")


def show_quiz(msg):
    quiz = msg["quiz"]
    questions = quiz["questions"]
    sw = quiz.get("lang") == "sw"
    letters = "ABCD"
    result = msg.get("result")
    if result is None:
        with st.form(f"quiz_{msg.get('id')}"):
            answers = []
            for n, q in enumerate(questions, 1):
                answers.append(st.radio(f"**{n}. {q['question']}**", range(4), index=None,
                                        format_func=lambda i, q=q: f"{letters[i]}. {q['options'][i]}",
                                        key=f"q_{msg.get('id')}_{n}"))
            if st.form_submit_button("Submit for marking / Tuma ili kusahihishwa", type="primary"):
                result = mark(questions, answers)
                msg["answers"], msg["result"] = answers, result
                if msg.get("id") and st.session_state.chat_id:
                    chat_store.update_message(SID, st.session_state.chat_id, msg["id"],
                                              answers=answers, result=result)
                st.rerun()
        return
    st.markdown(f"### {'Alama' if sw else 'Score'}: {result['score']} / {result['total']}")
    st.markdown(quiz_feedback(result["score"], result["total"], quiz.get("lang")))
    for n, (q, r) in enumerate(zip(questions, result["results"]), 1):
        right = q["answer_index"]
        chosen = r["chosen"]
        mark_icon = "✅" if r["correct"] else "❌"
        st.markdown(f"{mark_icon} **{n}. {q['question']}**")
        lines = []
        if chosen is None:
            lines.append("Not answered / Hukujibu")
        elif not r["correct"]:
            lines.append(f"{'Jibu lako' if sw else 'Your answer'}: {letters[chosen]}. "
                         f"{q['options'][chosen]}")
        lines.append(f"{'Jibu sahihi' if sw else 'Correct answer'}: **{letters[right]}. "
                     f"{q['options'][right]}**")
        if q.get("explanation"):
            lines.append(q["explanation"])
        st.markdown("  \n".join(lines))
        st.markdown("<small>" + note_link(q["source_chunk_id"], "📘 " + q["source_heading"])
                    + "</small>", unsafe_allow_html=True)
    st.caption(("Maswali yametungwa na AI kutoka kwenye notes; jibu likionekana si sahihi, "
                "angalia notes au muulize mwalimu." if sw else
                "Questions are written by AI from the notes; if an answer looks wrong, check "
                "the note or ask your teacher.") + f" ({quiz.get('model') or '-'})")
    st.button("🔄 New questions / Maswali mapya", key=f"newq_{msg.get('id')}",
              on_click=send, args=(("Nipime (maswali mapya): " if sw else "Quiz me (new questions): ")
                                   + quiz.get("topic", ""), quiz["topic_id"]))


def handle_quiz(text, quiz_topic=None):
    """'Quiz me: <topic>' / 'nipime' -> a quiz message (or a short reply)."""
    lang = detect_language(text) if not text.lower().startswith("quiz") else "en"
    if text.lower().startswith(("nipime", "niulize", "nijaribu")):
        lang = "sw"
    new = "new questions" in text.lower() or "maswali mapya" in text.lower()
    # the topic: the one picked on the left, else one named in the message,
    # else the topic of the last answer's best source
    query = QUIZ_RE.sub("", text).split(":", 1)[-1].strip()
    query = re.sub(r"^(?:me\s+)?(?:\(?(?:new questions|maswali mapya)\)?\s*)?"
                   r"(?:on|about|in|kuhusu|juu ya)?\s*", "", query, flags=re.I).strip(" ?.")
    tid = quiz_topic or topic_id
    if not tid and not query:
        for m in reversed(st.session_state.messages):
            if m.get("sources"):
                tid = topic_of(m["sources"][0])
                break
            if m.get("quiz"):
                tid = m["quiz"]["topic_id"]
                break
    if not tid and query:
        names = {t["title"].lower(): t["topic_id"] for f in get_topics()["forms"] for t in f["topics"]}
        tid = names.get(query.lower())
    quiz = make_quiz(tid, lang, new=new, query=None if tid else query, form=form)
    intro = (f"Maswali {len(quiz['questions'])} kuhusu **{quiz.get('topic')}**. Chagua jibu moja "
             "kwa kila swali, kisha bofya Tuma." if lang == "sw" else
             f"{len(quiz['questions'])} questions on **{quiz.get('topic')}**. Pick one answer "
             "for each, then press Submit.")
    return {"role": "assistant", "content": intro, "kind": "quiz", "quiz": quiz,
            "answers": None, "result": None}


def topic_of(source):
    """topic_id of a source note (by its title)."""
    titles = {t["title"].lower(): t["topic_id"] for f in get_topics()["forms"] for t in f["topics"]}
    return titles.get((source.get("topic") or "").lower())

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("kind") == "quiz":
            show_quiz(msg)
        elif msg["role"] == "assistant":
            show_sources(msg)

question = st.chat_input("Ask a chemistry question / Uliza swali la kemia")
quiz_topic = None
if st.session_state.get("pending"):
    question = st.session_state.pop("pending")
    quiz_topic = st.session_state.pop("pending_quiz_topic", None)
if question:
    history = [m for m in st.session_state.messages if m.get("kind") != "quiz"]
    save({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if QUIZ_RE.match(question):
            with st.spinner("Preparing your quiz (up to a minute)... / Ninaandaa maswali..."):
                try:
                    msg = handle_quiz(question, quiz_topic)
                except Exception as e:  # noqa: BLE001
                    text = str(e)
                    msg = {"role": "assistant", "content": (
                        "Pick a topic on the left (or say e.g. *Quiz me on acids*), then try "
                        "again. / Chagua mada upande wa kushoto, kisha ujaribu tena."
                        if "pick a topic" in text else friendly_error(e))}
        else:
            try:
                with st.spinner("Mwalimu is thinking... / Mwalimu anafikiria..."):
                    gen, info = stream_ask(question, form, topic_id, history)
                    first = next(gen, "")  # the spinner shows until the first words arrive
                text = st.write_stream(__import__("itertools").chain([first], gen))
                if isinstance(text, list):
                    text = "".join(str(x) for x in text)
                info.pop("attempts", None)
                msg = {"role": "assistant", **info, "content": info.get("answer") or text}
            except Exception as e:  # noqa: BLE001
                msg = {"role": "assistant", "content": friendly_error(e)}
        save(msg)
        st.rerun()
