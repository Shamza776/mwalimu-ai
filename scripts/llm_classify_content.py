"""LLM pass for Chemistry content blocks the rules could not settle.

Reads chemistry_content_typed.jsonl (from classify_chemistry_content.py),
sends every block with needs_llm=True to a free LLM, stores the answers in
llm_content_types.jsonl and always finishes by writing
chemistry_content_typed_merged.jsonl, so later steps never block.

Provider chain (first one with a key that passes a health check wins;
after repeated errors the next one takes over):
    1. OpenRouter  OPENROUTER_API_KEY  (a ":free" model)
    2. Gemini      GEMINI_API_KEY      (free-tier "flash" model, REST API)
    3. rules-only  no API calls; the merged file keeps the rule labels
Later runs with a key upgrade the labels in place (finished groups are
skipped), so the pass can be spread over several days.

Usage:
    python scripts/llm_classify_content.py --dry-run   # no API calls
    python scripts/llm_classify_content.py             # classify + merge
    python scripts/llm_classify_content.py --merge     # merge only

Settings (.env; keys are never printed):
    OPENROUTER_API_KEY, OPENROUTER_MODEL, OPENROUTER_DAILY_CAP (default 45)
    GEMINI_API_KEY,     GEMINI_MODEL,     GEMINI_DAILY_CAP     (default 200)

Groups: consecutive needs_llm blocks under the same section (else
subtopic, else topic) heading, split into chunks of at most GROUP_SIZE
blocks. One request per group. Free-tier safety: a per-provider requests
per minute limit, a per-provider daily cap counted in llm_request_log.json
(retries count too), exponential backoff on 429/5xx, and a clean stop when
every provider is capped or failing.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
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

GROUP_SIZE = 60
TEXT_LIMIT = 400
MAX_BACKOFF_TRIES = 5
# A provider is dropped after this many groups in a row fail.
MAX_FAILED_GROUPS = 3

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
    if not isinstance(data, dict):
        return {}, ["reply is not a JSON object"]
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


# ---------------------------------------------------------------- providers

class DailyCapReached(Exception):
    pass


class ProviderFailed(Exception):
    pass


def http_json(url, headers, body=None, method=None):
    req = urllib.request.Request(
        url, method=method or ("POST" if body is not None else "GET"),
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())


class Provider:
    name = ""
    rate_per_min = 10
    default_cap = 45

    def __init__(self, key):
        self.key = key
        self.cap = int(os.getenv(f"{self.name.upper()}_DAILY_CAP") or self.default_cap)
        self.model = None
        self.last = 0.0

    # request log shared by all providers: {"YYYY-MM-DD": {"openrouter": n}}
    @staticmethod
    def _load_log():
        if not REQUEST_LOG.exists():
            return {}
        log = json.loads(REQUEST_LOG.read_text())
        # older format {"date": n} counted OpenRouter only
        return {d: (v if isinstance(v, dict) else {"openrouter": v}) for d, v in log.items()}

    def used_today(self):
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self._load_log().get(day, {}).get(self.name, 0)

    def _count(self):
        log = self._load_log()
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        log.setdefault(day, {})
        log[day][self.name] = log[day].get(self.name, 0) + 1
        REQUEST_LOG.write_text(json.dumps(log, indent=1))

    def health_check(self):
        """Pick the model; raise on failure."""
        raise NotImplementedError

    def _call(self, prompt):
        raise NotImplementedError

    def chat(self, prompt):
        for attempt in range(MAX_BACKOFF_TRIES):
            if self.used_today() >= self.cap:
                raise DailyCapReached()
            wait = 60 / self.rate_per_min - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            self._count()
            try:
                return self._call(prompt) or ""
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    delay = 10 * 2 ** attempt
                    print(f"  {self.name}: HTTP {e.code}; retrying in {delay}s")
                    time.sleep(delay)
                    continue
                raise ProviderFailed(f"HTTP {e.code}") from None
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError,
                    ValueError) as e:
                delay = 10 * 2 ** attempt
                print(f"  {self.name}: {type(e).__name__}; retrying in {delay}s")
                time.sleep(delay)
        raise ProviderFailed("gave up after repeated errors")


class OpenRouter(Provider):
    name = "openrouter"
    rate_per_min = 18
    default_cap = 45
    api = "https://openrouter.ai/api/v1"
    preferred = ["llama-3.3-70b", "deepseek-chat", "qwen-2.5-72b", "qwen3",
                 "gemma-3-27b", "mistral-small", "llama"]

    def _headers(self):
        return {"Authorization": f"Bearer {self.key}",
                "X-Title": "Mwalimu AI content classifier"}

    def health_check(self):
        self.model = os.getenv("OPENROUTER_MODEL")
        models = http_json(self.api + "/models", self._headers()).get("data", [])
        if self.model:
            return
        free = [m for m in models if m.get("id", "").endswith(":free")]
        if not free:
            raise ProviderFailed("no ':free' models listed")
        for pref in self.preferred:
            hits = [m for m in free if pref in m["id"]]
            if hits:
                self.model = max(hits, key=lambda m: m.get("context_length") or 0)["id"]
                return
        self.model = max(free, key=lambda m: m.get("context_length") or 0)["id"]

    def _call(self, prompt):
        reply = http_json(self.api + "/chat/completions", self._headers(), {
            "model": self.model, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]})
        return reply["choices"][0]["message"]["content"]


class Gemini(Provider):
    name = "gemini"
    rate_per_min = 8
    default_cap = 200
    api = "https://generativelanguage.googleapis.com/v1beta"
    skip = ("thinking", "exp", "image", "tts", "live", "audio", "embedding", "vision")

    def _headers(self):
        return {"x-goog-api-key": self.key}

    def health_check(self):
        self.model = os.getenv("GEMINI_MODEL")
        models = http_json(self.api + "/models?pageSize=200", self._headers()).get("models", [])
        if self.model:
            return
        flash = [m["name"].split("/", 1)[-1] for m in models
                 if "flash" in m.get("name", "")
                 and "generateContent" in m.get("supportedGenerationMethods", [])
                 and not any(s in m["name"] for s in self.skip)]
        if not flash:
            raise ProviderFailed("no flash model available")
        stable = [m for m in flash if "preview" not in m and "lite" not in m]
        self.model = sorted(stable or flash)[-1]

    def _call(self, prompt):
        url = f"{self.api}/models/{urllib.parse.quote(self.model)}:generateContent"
        reply = http_json(url, self._headers(), {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0,
                                 "responseMimeType": "application/json"}})
        return "".join(p.get("text", "")
                       for p in reply["candidates"][0]["content"]["parts"])


PROVIDERS = [(OpenRouter, "OPENROUTER_API_KEY"), (Gemini, "GEMINI_API_KEY")]


def available_providers():
    """Providers with a key that pass a health check, in chain order."""
    ready = []
    for cls, env in PROVIDERS:
        key = os.getenv(env)
        if not key:
            print(f"{cls.name}: no {env} in .env; skipped")
            continue
        provider = cls(key)
        try:
            provider.health_check()
        except (urllib.error.URLError, TimeoutError, ValueError, ProviderFailed) as e:
            reason = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else str(e)
            print(f"{cls.name}: health check failed ({reason[:120]}); skipped")
            continue
        print(f"{cls.name}: ready, model {provider.model}, "
              f"used today {provider.used_today()}/{provider.cap}")
        ready.append(provider)
    return ready


# ---------------------------------------------------------------- steps

def classify_group(provider, group, by_id):
    prompt = build_prompt(group, by_id)
    results, problems = parse_reply(provider.chat(prompt), group)
    if problems:
        print(f"  {group['group_id']}: {problems[:3]}; retrying once")
        retry = (prompt + "\n\nYour previous reply was rejected: "
                 + "; ".join(problems[:5])
                 + ". Use only the listed ids and allowed labels.")
        again, _ = parse_reply(provider.chat(retry), group)
        results.update(again)
    return results


def run(groups, by_id, dry_run):
    done = {r["group_id"] for r in load_jsonl(RESULTS_FILE)}
    todo = [g for g in groups if g["group_id"] not in done]
    blocks = sum(len(g["ids"]) for g in groups)
    print(f"Blocks needing LLM: {blocks}")
    print(f"Groups (requests): {len(groups)}  done: {len(done)}  to do: {len(todo)}")
    for cls, _ in PROVIDERS:
        cap = int(os.getenv(f"{cls.name.upper()}_DAILY_CAP") or cls.default_cap)
        print(f"  {cls.name}: daily cap {cap} -> about {-(-len(todo) // cap)} day(s) alone")

    if dry_run:
        if todo:
            sample = max(todo[:20], key=lambda g: len(g["ids"]))
            print(f"\nSample prompt (group {sample['group_id']}, "
                  f"{len(sample['ids'])} blocks):\n" + "-" * 60)
            print(build_prompt(sample, by_id))
        return

    providers = available_providers() if todo else []
    if todo and not providers:
        print("\nRULES-ONLY MODE: no LLM provider is available. "
              "The merged file keeps the rule labels; run again with a key to upgrade.")
        return

    labelled = 0
    with RESULTS_FILE.open("a", encoding="utf-8") as out:
        for n, group in enumerate(todo, 1):
            results = None
            while providers and results is None:
                provider = providers[0]
                try:
                    results = classify_group(provider, group, by_id)
                    provider.failed = 0
                except DailyCapReached:
                    print(f"{provider.name}: daily cap {provider.cap} reached; next provider")
                    providers.pop(0)
                except ProviderFailed as e:
                    provider.failed = getattr(provider, "failed", 0) + 1
                    print(f"  {provider.name}: {group['group_id']} failed ({e})")
                    if provider.failed >= MAX_FAILED_GROUPS:
                        print(f"{provider.name}: {provider.failed} failures in a row; "
                              "next provider")
                        providers.pop(0)
                    else:
                        break   # skip this group for now; retried on a later run
            if not providers:
                print("\nNo provider left (capped or failing). Stopping; "
                      "run again later to continue. Unfinished blocks keep rule labels.")
                break
            if results is None:
                continue
            out.write(json.dumps({
                "group_id": group["group_id"], "provider": provider.name,
                "model": provider.model,
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "results": results,
                "missing": [b for b in group["ids"] if b not in results],
            }, ensure_ascii=False) + "\n")
            out.flush()
            labelled += len(results)
            print(f"[{n}/{len(todo)}] {provider.name} {group['group_id']}: "
                  f"{len(results)}/{len(group['ids'])} labelled")
    print(f"Blocks labelled this run: {labelled}")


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
    print(f"\nMERGE: {len(merged)} rows; LLM labels {len(llm)} of {need} blocks "
          f"needing LLM; the rest keep rule labels")
    print(f"Output: {MERGED_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="count groups and print one sample prompt; no API calls")
    parser.add_argument("--merge", action="store_true",
                        help="only write chemistry_content_typed_merged.jsonl")
    args = parser.parse_args()

    load_dotenv(BASE / ".env")
    records = load_jsonl(INPUT_FILE)
    by_id = {r.get("block_id"): r for r in records if r.get("block_id")}

    if not args.merge:
        run(build_groups(records, by_id), by_id, args.dry_run)
    if not args.dry_run:
        merge(records)


if __name__ == "__main__":
    main()
