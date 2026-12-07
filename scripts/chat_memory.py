"""Conversation memory for the tutor, rule-based (no extra LLM call).

  - is_followup(message): "why?", "give an example", "eleza zaidi", "na uses
    zake je?", "sasa hiyo reaction ni exothermic ama?" ... a message that
    only makes sense with the previous question.
  - standalone_query(message, history): the text used for retrieval (and for
    the "not in notes" check). A follow-up is joined to the previous
    standalone question; any other message is used as it is.
  - recent_history(history): the last MAX_TURNS question/answer pairs for the
    prompt, long answers shortened.
  - detect_language(text): "sw" or "en" (Sheng / mixed counts as "sw" when it
    has enough Kiswahili words), used to choose the quiz language.

history is a list of {"role": "user"|"assistant", "content": str}, oldest first.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keyword_index import tokenize  # noqa: E402

MAX_TURNS = 4
MAX_ANSWER_CHARS = 900
MAX_QUERY_CHARS = 600

FOLLOWUP_START_RE = re.compile(
    r"^\s*(?:why|how come|and|so|but|what about|what else|then|kwa ?nini|mbona|na|sasa|"
    r"eleza zaidi|elezea zaidi|eleza tena|zaidi|fafanua|give (?:me )?(?:an? |another |more )?"
    r"examples?|another example|for example|example|mfano|nipe mfano|toa mfano|"
    r"explain (?:more|further|again|that|it|this|simply|in)|elaborate|simplify|simpler|"
    r"in simple|in (?:kiswahili|swahili|english|sheng)|kwa (?:kiswahili|kizungu|sheng)|"
    r"what does (?:that|it|this) mean|meaning|maana yake|sielewi|i don'?t (?:get|understand)|"
    r"repeat|tena|ebu|hebu|si ueleze|ok(?:ay)?|sawa|eeh|ehe|yes|ndio|really)\b", re.I)
REFERENCE_RE = re.compile(
    r"\b(?:it|its|this|that|these|those|they|them|their|hii|hiyo|hizo|hayo|hio|ile|hizi|"
    r"yake|zake|yao|zao|wake|lake|hicho|hilo|huo)\b", re.I)
# words that say what kind of answer is wanted, not what it is about
GENERIC = set("""
give example examples explain explanation more simply simple simpler again uses use used
mean means meaning further detail details elaborate another why else tell show say said
answer understand okay please thanks thank kindly also step steps short shorter long
longer point points summary summarise summarize again english kiswahili swahili sheng
question questions sir madam teacher mwalimu
""".split())
SWAHILI_WORDS = set("""
ni na ya wa za la kwa je nini gani aje huwa hii hiyo hizi hizo katika kutoka kama au pia
tu sana ile kuhusu kati hadi bila ili lakini kwamba yake zake yao wake ndio ndiyo hapo
pale tena eleza elezea nieleze fafanua mfano nipe toa zaidi kwanini mbona sasa ama
inatumika hutumika huundwa hutengenezwa jinsi namna mchoro picha onyesha nionyeshe
maana sielewi tafadhali swali maswali jibu majibu nipime mtihani mada kidato kemia
asidi besi chumvi gesi maji hewa joto uyeyushaji mkunjo matokeo athari kutenganisha
""".split())


def _content_words(text):
    from search_chemistry import get_bm25
    bm = get_bm25()
    return [t for t in tokenize(text)
            if len(t) >= 3 and not t.isdigit() and t not in GENERIC and t in bm.idf]


def is_followup(message):
    """True when the message needs the previous question to make sense."""
    words = message.split()
    content = _content_words(message)
    if not content:
        return True
    if FOLLOWUP_START_RE.match(message) and len(content) <= 1 and len(words) <= 6:
        return True
    return bool(REFERENCE_RE.search(message)) and len(content) <= 2 and len(words) <= 12


def standalone_query(message, history=None):
    """Retrieval text for message given the earlier turns (rule-based)."""
    users = [m["content"] for m in history or [] if m.get("role") == "user" and m.get("content")]
    if not users or not is_followup(message):
        return message
    previous = standalone_query(users[-1], [{"role": "user", "content": u} for u in users[:-1]])
    return (previous + " " + message)[-MAX_QUERY_CHARS:]


def recent_history(history, max_turns=MAX_TURNS):
    """Last max_turns user/assistant pairs as (role, text) for the prompt."""
    msgs = [m for m in history or [] if m.get("role") in ("user", "assistant") and m.get("content")]
    msgs = msgs[-2 * max_turns:]
    out = []
    for m in msgs:
        text = m["content"].strip()
        if m["role"] == "assistant" and len(text) > MAX_ANSWER_CHARS:
            text = text[:MAX_ANSWER_CHARS].rsplit(" ", 1)[0] + " …"
        out.append(("human" if m["role"] == "user" else "ai", text))
    return out


def detect_language(text):
    """'sw' if the text has at least two Kiswahili words (or one in a short text), else 'en'."""
    toks = re.findall(r"[a-zA-Z']+", (text or "").lower())
    sw = sum(1 for t in toks if t in SWAHILI_WORDS)
    return "sw" if sw >= 2 or (sw == 1 and len(toks) <= 3) else "en"
