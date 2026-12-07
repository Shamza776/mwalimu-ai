"""Multiple-choice quiz from a topic's notes (version 1).

    make_quiz(topic_id, lang="en"|"sw", llms, new=False) -> {quiz_id, topic_id,
        lang, model, cached, questions[{question, options[4], answer_index,
        explanation, source_chunk_id, source_heading}]}
    mark(questions, answers) -> {score, total, results[...]}   (no LLM)

Generation: QUIZ_CHUNKS notes of the topic are picked (a different sample
for "new questions"), and one call to the free LLM chain (rag_tutor) asks for
N_ASK questions as strict JSON, built only from those notes. Questions are
validated (4 different options, answer index 0-3, source note among the
notes given); a reply with bad JSON or fewer than N_QUESTIONS good questions
is retried once. Quizzes are cached per topic and language in
storage/chats.sqlite, so the same quiz is reused until the student asks for
new questions.

Marking is deterministic against the answer key.
"""

import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat_store  # noqa: E402
from topic_guide import _chunks, clean_heading  # noqa: E402

N_QUESTIONS = 5
N_ASK = 7            # ask for a few extra; bad ones are dropped
QUIZ_CHUNKS = 6
CHUNK_CHARS = 1400
QUIZ_KINDS = {"teaching", "question_answer", "experiment", "worked_example", "revision", "table"}
QUIZ_RE = re.compile(r"^\s*(?:/?quiz|nipime|nipe quiz|test me|nijaribu|niulize maswali)\b", re.I)

PROMPT_EN = """You are a Kenyan KCSE chemistry teacher (8-4-4 syllabus) setting a short \
multiple-choice quiz for a Form {form} student on "{topic}".

Write {n} questions in English, using ONLY the facts in the NOTES below. Rules:
- Each question has exactly 4 options and exactly one correct option.
- Wrong options must be plausible but clearly wrong according to the notes.
- Copy formulas, equations, units and numbers exactly as in the notes.
- Do not ask about figures, diagrams or lettered substances (A, B, X...).
- Mix the position of the correct option.
- "explanation": one or two sentences saying why the answer is correct, from the notes.
- "source_chunk_id": the id of the note the question comes from (one of the ids shown).
Return ONLY JSON, no other text:
{{"questions": [{{"question": "...", "options": ["...", "...", "...", "..."],
"answer_index": 0, "explanation": "...", "source_chunk_id": "..."}}]}}

NOTES:
{notes}"""

PROMPT_SW = """Wewe ni mwalimu wa Kemia wa KCSE (mtaala wa 8-4-4) nchini Kenya. Tunga \
maswali mafupi ya kuchagua jibu kwa mwanafunzi wa Kidato cha {form} kuhusu "{topic}".

Andika maswali {n} kwa Kiswahili sanifu, ukitumia ukweli ulio kwenye NOTES pekee. Kanuni:
- Kila swali liwe na majibu 4 hasa na jibu moja tu sahihi.
- Majibu yasiyo sahihi yaonekane ya kweli lakini yawe makosa kulingana na notes.
- Tumia istilahi za Kemia za KCSE kwa Kiswahili; kama huna uhakika na istilahi, acha \
neno la Kiingereza. Nakili fomula, milinganyo, vipimo na namba kama zilivyo kwenye notes.
- Usiulize kuhusu michoro wala vitu vyenye herufi (A, B, X...).
- Badilisha nafasi ya jibu sahihi.
- "explanation": sentensi moja au mbili kwa Kiswahili zinazoeleza kwa nini jibu ni sahihi.
- "source_chunk_id": kitambulisho cha notes ambapo swali limetoka (mojawapo ya zilizoonyeshwa).
Rudisha JSON PEKEE (funguo za JSON zibaki kwa Kiingereza), bila maandishi mengine:
{{"questions": [{{"question": "...", "options": ["...", "...", "...", "..."],
"answer_index": 0, "explanation": "...", "source_chunk_id": "..."}}]}}

NOTES:
{notes}"""


def topic_chunks(topic_id):
    return [c for c in _chunks() if c.get("topic_id") == topic_id]


def pick_chunks(topic_id, seed):
    """QUIZ_CHUNKS substantial notes of the topic, spread over its subtopics."""
    chunks = [c for c in topic_chunks(topic_id)
              if c.get("chunk_kind") in QUIZ_KINDS and len(c["text"]) >= 300
              and str(c.get("has_low_confidence_answer")) != "True"]
    rng = random.Random(seed)
    rng.shuffle(chunks)
    picked, seen_sub = [], set()
    for c in chunks:  # one per subtopic first, then fill
        if c.get("subtopic_heading") not in seen_sub:
            picked.append(c)
            seen_sub.add(c.get("subtopic_heading"))
        if len(picked) == QUIZ_CHUNKS:
            break
    for c in chunks:
        if len(picked) == QUIZ_CHUNKS:
            break
        if c not in picked:
            picked.append(c)
    return picked


def reply_text(reply):
    """Text of a chat reply; Gemini may return a list of content parts."""
    content = getattr(reply, "content", reply)
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content or ""


def parse_json(text):
    """The first JSON object in an LLM reply (code fences allowed)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", (text or "").strip())
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def validate(obj, allowed, headings):
    good = []
    for q in (obj.get("questions") if isinstance(obj, dict) else None) or []:
        try:
            question = " ".join(str(q["question"]).split())
            options = [" ".join(str(o).split()) for o in q["options"]]
            idx = int(q["answer_index"])
            source = str(q["source_chunk_id"]).strip()
        except (KeyError, TypeError, ValueError):
            continue
        options = [re.sub(r"^\(?[A-Da-d][.)]\s+", "", o) for o in options]
        if (len(question) < 8 or len(options) != 4 or not all(options)
                or len({o.lower() for o in options}) != 4 or not 0 <= idx <= 3
                or source not in allowed):
            continue
        good.append({"question": question, "options": options, "answer_index": idx,
                     "explanation": " ".join(str(q.get("explanation") or "").split()),
                     "source_chunk_id": source, "source_heading": headings[source]})
    return good


def generate(topic_id, lang, llms, seed):
    from langchain_core.prompts import ChatPromptTemplate
    from rag_tutor import resilient_llm
    chunks = pick_chunks(topic_id, seed)
    if not chunks:
        raise ValueError(f"no notes for topic {topic_id}")
    form = chunks[0]["form_level"]
    topic = clean_heading(chunks[0]["heading_path"].split(" > ")[1])
    notes = "\n\n".join(f"[id: {c['chunk_id']}] [{c['heading_path']}]\n{c['text'][:CHUNK_CHARS]}"
                        for c in chunks)
    headings = {c["chunk_id"]: c["heading_path"] for c in chunks}
    prompt = ChatPromptTemplate.from_messages(
        [("human", PROMPT_SW if lang == "sw" else PROMPT_EN)])
    used, best, errors = {}, [], []
    for _ in range(2):  # one retry on bad JSON / too few good questions
        reply = (prompt | resilient_llm(llms, used)).invoke(
            {"form": form, "topic": topic, "n": N_ASK, "notes": notes})
        try:
            good = validate(parse_json(reply_text(reply)), set(headings), headings)
        except ValueError as e:
            errors.append(str(e))
            continue
        if len(good) > len(best):
            best = good
        if len(best) >= N_QUESTIONS:
            break
    if not best:
        raise RuntimeError("quiz generation failed: " + "; ".join(errors or ["no valid questions"]))
    return best[:N_QUESTIONS], used.get("model"), topic


def make_quiz(topic_id, lang="en", llms=None, new=False):
    """A quiz for the topic: the latest cached one, or a new one (new=True or none cached)."""
    lang = "sw" if lang == "sw" else "en"
    with chat_store.connect() as con:
        rows = con.execute("SELECT id, model, questions FROM quizzes WHERE topic_id = ? AND "
                           "lang = ? ORDER BY id DESC", (topic_id, lang)).fetchall()
    if rows and not new:
        r = rows[0]
        return {"quiz_id": r["id"], "topic_id": topic_id, "lang": lang, "model": r["model"],
                "cached": True, **json.loads(r["questions"])}
    if llms is None:
        from rag_tutor import get_llms
        llms = get_llms()
    questions, model, topic = generate(topic_id, lang, llms, seed=f"{topic_id}:{len(rows)}")
    data = {"topic": topic, "questions": questions}
    with chat_store.connect() as con:
        cur = con.execute("INSERT INTO quizzes (topic_id, lang, model, questions, created) "
                          "VALUES (?, ?, ?, ?, ?)",
                          (topic_id, lang, model, json.dumps(data, ensure_ascii=False), time.time()))
        quiz_id = cur.lastrowid
    return {"quiz_id": quiz_id, "topic_id": topic_id, "lang": lang, "model": model,
            "cached": False, **data}


def resolve_topic(text, form=None):
    """Topic of the best-matching note for free text ("quiz me on acids"), or None."""
    words = QUIZ_RE.sub("", text or "").strip(" :,-?")
    if len(words) < 3:
        return None
    from search_chemistry import search
    hits = search(words, form=form, k=1)
    if not hits or (hits[0].get("dense_top_score") or 0) < 0.42:
        return None
    return hits[0].get("topic_id") or None


def mark(questions, answers):
    """answers: list of chosen option indexes (None = not answered)."""
    results = []
    for q, a in zip(questions, list(answers) + [None] * (len(questions) - len(answers))):
        results.append({"chosen": a, "correct": a == q["answer_index"]})
    score = sum(r["correct"] for r in results)
    return {"score": score, "total": len(questions), "results": results}


def feedback(score, total, lang="en"):
    """Short encouragement in the student's language (no LLM)."""
    ratio = score / total if total else 0
    if lang == "sw":
        if ratio == 1:
            return "Hongera! Umepata yote sahihi. Endelea hivyo!"
        if ratio >= 0.6:
            return "Kazi nzuri! Soma maelezo ya maswali uliyokosa, kisha jaribu maswali mapya."
        return ("Usikate tamaa. Soma notes zilizoonyeshwa kwa kila swali, kisha jaribu tena.")
    if ratio == 1:
        return "Excellent! All correct. Keep it up!"
    if ratio >= 0.6:
        return "Good work! Read the explanations for the ones you missed, then try new questions."
    return "Keep going. Read the notes linked to each question, then try again."


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("topic_id")
    parser.add_argument("--lang", default="en", choices=["en", "sw"])
    parser.add_argument("--new", action="store_true", help="generate new questions")
    args = parser.parse_args()
    q = make_quiz(args.topic_id, args.lang, new=args.new)
    print(json.dumps(q, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
