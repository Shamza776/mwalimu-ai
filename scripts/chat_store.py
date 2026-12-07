"""Saved chats without accounts (SQLite, storage/chats.sqlite, not in git).

Each browser gets an anonymous id (sid). A chat belongs to one sid; its title
is the first question. Messages keep the answer extras (sources, figures,
quiz) as JSON so a reopened chat looks the same.

On Streamlit Community Cloud the disk is not kept when the app restarts, so
saved chats can disappear there.
"""

import json
import sqlite3
import time
import uuid
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
DB_FILE = BASE / "storage" / "chats.sqlite"
TITLE_CHARS = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    chat_id TEXT PRIMARY KEY, sid TEXT NOT NULL, title TEXT,
    created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS chats_sid ON chats (sid, updated);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL, role TEXT NOT NULL,
    content TEXT, extra TEXT, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS messages_chat ON messages (chat_id, id);
CREATE TABLE IF NOT EXISTS quizzes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, topic_id TEXT NOT NULL, lang TEXT NOT NULL,
    model TEXT, questions TEXT NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS quizzes_topic ON quizzes (topic_id, lang, id);
"""


def connect(path=None):
    path = Path(path or DB_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def new_sid():
    return uuid.uuid4().hex


def valid_sid(sid):
    return isinstance(sid, str) and len(sid) == 32 and all(c in "0123456789abcdef" for c in sid)


def create_chat(sid, title=None):
    chat_id = uuid.uuid4().hex
    now = time.time()
    with connect() as con:
        con.execute("INSERT INTO chats VALUES (?, ?, ?, ?, ?)",
                    (chat_id, sid, (title or "")[:TITLE_CHARS] or None, now, now))
    return chat_id


def list_chats(sid, limit=30):
    with connect() as con:
        rows = con.execute("SELECT chat_id, title, updated FROM chats WHERE sid = ? "
                           "ORDER BY updated DESC LIMIT ?", (sid, limit)).fetchall()
    return [dict(r) for r in rows]


def owns(sid, chat_id):
    with connect() as con:
        return con.execute("SELECT 1 FROM chats WHERE chat_id = ? AND sid = ?",
                           (chat_id, sid)).fetchone() is not None


def add_message(sid, chat_id, msg):
    """Store one message ({role, content, ...extras}); returns its id. The
    first user message becomes the chat title."""
    if not owns(sid, chat_id):
        raise KeyError(chat_id)
    extra = {k: v for k, v in msg.items() if k not in ("role", "content", "id")}
    now = time.time()
    with connect() as con:
        cur = con.execute("INSERT INTO messages (chat_id, role, content, extra, created) "
                          "VALUES (?, ?, ?, ?, ?)",
                          (chat_id, msg["role"], msg.get("content") or "",
                           json.dumps(extra, ensure_ascii=False), now))
        con.execute("UPDATE chats SET updated = ? WHERE chat_id = ?", (now, chat_id))
        if msg["role"] == "user":
            con.execute("UPDATE chats SET title = ? WHERE chat_id = ? AND title IS NULL",
                        (" ".join((msg.get("content") or "").split())[:TITLE_CHARS], chat_id))
        return cur.lastrowid


def update_message(sid, chat_id, message_id, **extra):
    """Merge fields into a stored message's extras (e.g. a quiz's answers and score)."""
    if not owns(sid, chat_id):
        raise KeyError(chat_id)
    with connect() as con:
        row = con.execute("SELECT extra FROM messages WHERE id = ? AND chat_id = ?",
                          (message_id, chat_id)).fetchone()
        if row is None:
            raise KeyError(message_id)
        data = json.loads(row["extra"] or "{}")
        data.update(extra)
        con.execute("UPDATE messages SET extra = ? WHERE id = ?",
                    (json.dumps(data, ensure_ascii=False), message_id))


def get_messages(sid, chat_id):
    if not owns(sid, chat_id):
        return []
    with connect() as con:
        rows = con.execute("SELECT id, role, content, extra FROM messages WHERE chat_id = ? "
                           "ORDER BY id", (chat_id,)).fetchall()
    out = []
    for r in rows:
        msg = json.loads(r["extra"] or "{}")
        msg.update(id=r["id"], role=r["role"], content=r["content"])
        out.append(msg)
    return out


def delete_chat(sid, chat_id):
    with connect() as con:
        n = con.execute("DELETE FROM chats WHERE chat_id = ? AND sid = ?", (chat_id, sid)).rowcount
        if n:
            con.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
    return bool(n)
