"""LLM pass for Chemistry content blocks the rules could not settle.

Reads chemistry_content_typed.jsonl (from classify_chemistry_content.py),
sends every block with needs_llm=True to an OpenRouter free model, and
stores the answers in llm_content_types.jsonl. A separate --merge step
writes chemistry_content_typed_merged.jsonl.

Usage:
    python scripts/llm_classify_content.py --dry-run   # no API calls
    python scripts/llm_classify_content.py             # classify (resumable)
    python scripts/llm_classify_content.py --merge     # write merged file

Settings (.env):
    OPENROUTER_API_KEY     required for a real run (never printed)
    OPENROUTER_MODEL       optional; default = a ":free" model chosen from
                           https://openrouter.ai/api/v1/models
    OPENROUTER_DAILY_CAP   optional; requests per UTC day (default 45)

Groups: consecutive needs_llm blocks under the same section (else
subtopic, else topic) heading, split
into chunks of at most GROUP_SIZE blocks. One request per group.
Free-tier safety: at most RATE_PER_MIN requests per minute, a daily cap
counted in llm_request_log.json (retries count too), exponential backoff
on 429/5xx, and a clean stop when the cap is reached. Finished groups are
skipped on the next run.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"
INPUT_FILE = DATA / "chemistry_content_typed.jsonl"
RESULTS_FILE = DATA / "llm_content_types.jsonl"
REQUEST_LOG = DATA / "llm_request_log.json"
MERGED_FILE = DATA / "chemistry_content_typed_merged.jsonl"

API = "https://openrouter.ai/api/v1"
GROUP_SIZE = 60
TEXT_LIMIT = 400
RATE_PER_MIN = 18
DEFAULT_DAILY_CAP = 45
MAX_BACKOFF_TRIES = 5

LABELS = [
    "explanatory_notes", "definition", "example", "calculation",
    "experiment", "procedure", "observation", "explanation",
    "comparison_table", "data_table", "chemical_equation",
    "structural_formula", "revision_question", "answer",
    "visual_reference", "list_item", "other",
]
LABEL_HELP = """\
explanatory_notes: teaching prose / facts / notes
definition: defines a term
example: a worked or illustrative example (not the calculation lines)
calculation: a step of a numerical working (moles, mass, ∆H, =)
experiment: experiment title, aim, apparatus, "you are provided with"
procedure: an instruction step of an experiment
observation: what is seen in an experiment (colour, gas, precipitate)
explanation: explains why an observation/result happens
comparison_table / data_table: tables (text vs numeric)
chemical_equation: word, formula, ionic or structural equation
structural_formula: a structure drawn with letters and bonds
revision_question: an exam/practice question or question part
answer: an answer or marking-scheme point to a question
visual_reference: refers to / is part of a diagram, graph or sketch
list_item: a list entry that fits no other label
other: fragments, stray numbers, anything else"""

# Preferred free models, best first (substring match on the model id).
PREFERRED = ["llama-3.3-70b", "deepseek-chat", "qwen-2.5-72b", "qwen3", "gemma-3-27b",
             "mistral-small", "llama"]


def load_jsonl(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def raw_text(record):
    if record.get("block_type") == "table":
        return " | ".join(c.get("text", "") for row in record.get("rows") or []
                          for c in row.get("cells", []))
    return record.get("text") or ""


def clean(text, limit=TEXT_LIMIT):
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit] + "…"


def heading_path(record, by_id):
    parts = []
    for key in ("topic_block_id", "subtopic_block_id", "section_block_id"):
        bid = record.get(key)
        if bid and bid in by_id:
            parts.append(clean(by_id[bid].get("text") or "", 80))
    form = record.get("form_level")
    return " > ".join(([f"Form {form}"] if form else []) + parts)


def build_groups(records, by_id):
    groups = []
    current = None
    for r in records:
        if not r.get("needs_llm"):
            continue
        parent = (r.get("section_block_id") or r.get("subtopic_block_id")
                  or r.get("topic_block_id") or r.get("parent_block_id"))
        if current is None or current["parent"] != parent or len(current["ids"]) >= GROUP_SIZE:
            n = sum(1 for g in groups if g["parent"] == parent)
            current = {"group_id": f"{parent}#{n}", "parent": parent,
                       "path": heading_path(r, by_id), "ids": []}
            groups.append(current)
        current["ids"].append(r["block_id"])
    return groups


def build_prompt(group, by_id):
    lines = [
        "You classify blocks of a Kenyan KCSE (8-4-4) Chemistry revision booklet.",
        f"Section: {group['path']}",
        "",
        "Allowed labels:",
        LABEL_HELP,
        "",
        "Blocks (id | rule-based guess | text). The guess may be wrong.",
    ]
    for bid in group["ids"]:
        r = by_id[bid]
        lines.append(f"{bid} | {r.get('content_type')} | {clean(raw_text(r))}")
    lines += [
        "",
        "Reply with ONLY a JSON object, no prose, mapping every block id above to",
        '{"type": <one allowed label>, "confidence": "high" or "low"}.',
    ]
    return "\n".join(lines)


def parse_reply(text, group):
    """Return (valid results, list of problems)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1])
    except (ValueError, TypeError):
        return {}, ["reply is not valid JSON"]
    wanted = set(group["ids"])
    results, problems = {}, []
    for bid, value in data.items():
        if bid not in wanted:
            problems.append(f"unknown id {bid}")
            continue
        label = value.get("type") if isinstance(value, dict) else value
        conf = value.get("confidence", "low") if isinstance(value, dict) else "low"
        if label not in LABELS:
            problems.append(f"unknown label {label!r} for {bid}")
            continue
        results[bid] = {"type": label, "confidence": conf if conf in ("high", "low") else "low"}
    missing = wanted - set(results)
    if missing:
        problems.append(f"{len(missing)} ids missing")
    return results, problems


# ---------------------------------------------------------------- API

class DailyCapReached(Exception):
    pass


class Client:
    def __init__(self, key, cap):
        self.key = key
        self.cap = cap
        self.last = 0.0
        self.log = json.loads(REQUEST_LOG.read_text()) if REQUEST_LOG.exists() else {}

    def _today(self):
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def used_today(self):
        return self.log.get(self._today(), 0)

    def _count(self):
        day = self._today()
        self.log[day] = self.log.get(day, 0) + 1
        REQUEST_LOG.write_text(json.dumps(self.log, indent=1))

    def _request(self, method, path, body=None):
        req = urllib.request.Request(
            API + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.key}",
                     "Content-Type": "application/json",
                     "X-Title": "Mwalimu AI content classifier"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode())

    def models(self):
        return self._request("GET", "/models").get("data", [])

    def chat(self, model, prompt):
        for attempt in range(MAX_BACKOFF_TRIES):
            if self.used_today() >= self.cap:
                raise DailyCapReached()
            wait = 60 / RATE_PER_MIN - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            self._count()
            try:
                reply = self._request("POST", "/chat/completions", {
                    "model": model,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": prompt}],
                })
                return reply["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    delay = 10 * 2 ** attempt
                    print(f"  HTTP {e.code}; retrying in {delay}s")
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from None
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError) as e:
                delay = 10 * 2 ** attempt
                print(f"  {type(e).__name__}; retrying in {delay}s")
                time.sleep(delay)
        raise RuntimeError("gave up after repeated errors")


def choose_model(client):
    chosen = os.getenv("OPENROUTER_MODEL")
    if chosen:
        return chosen
    free = [m for m in client.models() if m.get("id", "").endswith(":free")]
    if not free:
        sys.exit("No ':free' models listed by OpenRouter; set OPENROUTER_MODEL.")
    for pref in PREFERRED:
        hits = [m for m in free if pref in m["id"]]
        if hits:
            return max(hits, key=lambda m: m.get("context_length") or 0)["id"]
    return max(free, key=lambda m: m.get("context_length") or 0)["id"]


# ---------------------------------------------------------------- steps

def run(groups, by_id, dry_run):
    done = {r["group_id"] for r in load_jsonl(RESULTS_FILE)}
    todo = [g for g in groups if g["group_id"] not in done]
    cap = int(os.getenv("OPENROUTER_DAILY_CAP") or DEFAULT_DAILY_CAP)
    blocks = sum(len(g["ids"]) for g in groups)
    print(f"Blocks needing LLM: {blocks}")
    print(f"Groups (requests): {len(groups)}  done: {len(done)}  to do: {len(todo)}")
    print(f"Daily cap: {cap} -> about {-(-len(todo) // cap)} day(s) "
          f"(plus retries for invalid replies)")

    if dry_run:
        if todo:
            sample = max(todo[:20], key=lambda g: len(g["ids"]))
            print(f"\nSample prompt (group {sample['group_id']}, "
                  f"{len(sample['ids'])} blocks):\n" + "-" * 60)
            print(build_prompt(sample, by_id))
        return

    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set in .env; only --dry-run is possible.")
    client = Client(key, cap)
    model = choose_model(client)
    print(f"Model: {model}  used today: {client.used_today()}/{cap}")

    with RESULTS_FILE.open("a", encoding="utf-8") as out:
        for n, group in enumerate(todo, 1):
            prompt = build_prompt(group, by_id)
            try:
                results, problems = parse_reply(client.chat(model, prompt), group)
                if problems:
                    print(f"  {group['group_id']}: {problems[:3]}; retrying once")
                    retry = (prompt + "\n\nYour previous reply was rejected: "
                             + "; ".join(problems[:5])
                             + ". Use only the listed ids and allowed labels.")
                    again, problems = parse_reply(client.chat(model, retry), group)
                    results.update(again)
            except DailyCapReached:
                print(f"Daily cap of {cap} requests reached; run again tomorrow.")
                break
            out.write(json.dumps({
                "group_id": group["group_id"], "model": model,
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "results": results,
                "missing": [b for b in group["ids"] if b not in results],
            }, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{n}/{len(todo)}] {group['group_id']}: "
                  f"{len(results)}/{len(group['ids'])} labelled")


def merge(records):
    llm = {}
    for line in load_jsonl(RESULTS_FILE):
        for bid, value in line["results"].items():
            llm[bid] = (value, line["model"])

    merged = []
    for r in records:
        out = dict(r)
        out["content_type_rule"] = r.get("content_type")
        if r.get("block_id") in llm:
            value, model = llm[r["block_id"]]
            out.update(content_type=value["type"], content_type_source="llm",
                       content_type_confidence=value["confidence"],
                       content_type_cue=f"llm:{model}")
        merged.append(out)

    # Duplicates take their canonical block's final label.
    final = {o.get("block_id"): o for o in merged}
    for o in merged:
        canon = final.get(o.get("duplicate_of_block_id"))
        if o.get("is_duplicate") and canon and canon["content_type_source"] == "llm":
            o.update(content_type=canon["content_type"],
                     content_type_source="llm_via_canonical",
                     content_type_confidence=canon["content_type_confidence"],
                     content_type_cue=canon["content_type_cue"])

    with MERGED_FILE.open("w", encoding="utf-8") as f:
        for o in merged:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    need = sum(1 for r in records if r.get("needs_llm"))
    print(f"LLM labels merged: {len(llm)} of {need} blocks needing LLM")
    print(f"Output: {MERGED_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="count groups and print one sample prompt; no API calls")
    parser.add_argument("--merge", action="store_true",
                        help="write chemistry_content_typed_merged.jsonl")
    args = parser.parse_args()

    load_dotenv(BASE / ".env")
    records = load_jsonl(INPUT_FILE)
    by_id = {r.get("block_id"): r for r in records if r.get("block_id")}

    if args.merge:
        merge(records)
    else:
        run(build_groups(records, by_id), by_id, args.dry_run)


if __name__ == "__main__":
    main()
