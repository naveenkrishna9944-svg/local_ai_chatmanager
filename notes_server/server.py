"""A tiny MCP server that stores notes in SQLite.

Run by the chat app as a child process (stdio transport), so nothing here may
print to stdout - stdout is the MCP wire. Notes live in data/notes.db (or the
path in the NOTES_DB environment variable) and therefore survive restarts.

Four tools only, on purpose: a 2B model picks the right tool far more often
when it has few, clearly different ones to choose from.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DB_PATH = Path(
    os.environ.get("NOTES_DB")
    or Path(__file__).resolve().parent.parent / "data" / "notes.db"
)
MAX_NOTE_CHARS = 2000

mcp = FastMCP("notes", log_level="WARNING")  # keep the chat terminal clean


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS notes (
               id         INTEGER PRIMARY KEY AUTOINCREMENT,
               created_at TEXT NOT NULL,
               text       TEXT NOT NULL,
               tags       TEXT NOT NULL DEFAULT ''
           )"""
    )
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_notes_created_at ON notes(created_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_notes_tags ON notes(tags)")
    return conn


def _fmt(row) -> str:
    note_id, created, text, tags = row
    suffix = f" (tags: {tags})" if tags else ""
    return f"#{note_id} [{created}] {text}{suffix}"


@mcp.tool()
def save_note(text: str, tags: str = "") -> str:
    """Save a new note. Use when the user asks to remember, save or note something."""
    text = (text or "").strip()
    if not text:
        return "ERROR: note text is empty."
    if len(text) > MAX_NOTE_CHARS:
        return f"ERROR: note is too long ({len(text)} chars, max {MAX_NOTE_CHARS})."
    now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    with closing(_connect()) as conn, conn:  # inner `conn` = commit on success
        cur = conn.execute(
            "INSERT INTO notes (created_at, text, tags) VALUES (?, ?, ?)",
            (now, text, (tags or "").strip()),
        )
        note_id = cur.lastrowid
    return f"Saved note #{note_id}: {text}"


@mcp.tool()
def list_notes(limit: int = 50) -> str:
    """List saved notes, newest first. Use when the user wants to see all their notes."""
    limit = max(1, min(int(limit), 200))
    with closing(_connect()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
        rows = conn.execute(
            "SELECT id, created_at, text, tags FROM notes ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    if not rows:
        return "No notes saved yet."
    lines = [_fmt(r) for r in rows]
    header = f"{total} note(s) in total" + (
        f", showing the newest {len(rows)}:" if total > len(rows) else ":"
    )
    return "\n".join([header, *lines])


@mcp.tool()
def search_notes(keyword: str) -> str:
    """Search notes by keyword (case-insensitive). Several words match notes containing any of them."""
    words = [w for w in (keyword or "").lower().split() if len(w) >= 2]
    if not words:
        return "ERROR: give at least one keyword."
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT id, created_at, text, tags FROM notes ORDER BY id DESC"
        ).fetchall()
    # Filtering in Python (not SQL LIKE) keeps matching case-insensitive for
    # non-ASCII text too. Fine for thousands of notes; FTS5 is the upgrade path.
    scored = []
    for row in rows:
        haystack = f"{row[2]} {row[3]}".lower()
        score = sum(1 for w in words if w in haystack)
        if score:
            scored.append((score, row))
    if not scored:
        return f"No notes match: {' '.join(words)}"
    scored.sort(key=lambda s: -s[0])  # stable: newest first within equal scores
    top = scored[:20]
    header = f"{len(scored)} matching note(s)" + (
        f", showing best {len(top)}:" if len(scored) > len(top) else ":"
    )
    return "\n".join([header, *[_fmt(r) for _, r in top]])


@mcp.tool()
def delete_note(note_id: int, confirmed: bool = False) -> str:
    """Delete one saved note. Never set confirmed to true until the user explicitly approves."""
    try:
        note_id = int(note_id)
    except (TypeError, ValueError):
        return "ERROR: note_id must be an integer."
    if note_id < 1:
        return "ERROR: note_id must be positive."

    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT id, created_at, text, tags FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
        if row is None:
            return f"ERROR: note #{note_id} does not exist."
        if not confirmed:
            return (
                f"CONFIRMATION REQUIRED: Delete note #{note_id}: {row[2]} "
                "Ask the user to reply yes. Do not delete it yet."
            )
        with conn:
            conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
    return f"Deleted note #{note_id}: {row[2]}"


if __name__ == "__main__":
    mcp.run()  # stdio transport
