"""Forms and topics of the Chemistry notes, from the chunk metadata.

Shared by the FastAPI backend and the Streamlit UI (no web framework needed).
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CHUNKS_FILE = BASE / "data" / "processed" / "chemistry" / "chemistry_chunks.jsonl"


def load_topics(path=CHUNKS_FILE):
    """{"forms": [{form, topics: [{topic_id, title, chunks}]}]}; title = heading_path level 2."""
    titles = defaultdict(Counter)
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            if not c.get("topic_id"):
                continue
            parts = c["heading_path"].split(" > ")
            titles[(c["form_level"], c["topic_id"])][parts[1] if len(parts) > 1 else "?"] += 1
    forms = defaultdict(list)
    for (form, topic_id), counter in sorted(titles.items()):
        forms[form].append({"topic_id": topic_id, "title": counter.most_common(1)[0][0],
                            "chunks": sum(counter.values())})
    return {"forms": [{"form": f, "topics": forms[f]} for f in sorted(forms)]}


def topic_titles(topics):
    return {t["topic_id"]: t["title"] for f in topics["forms"] for t in f["topics"]}
