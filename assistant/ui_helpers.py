"""Shared helpers for UI backends (Web UI and Desktop App)."""
from __future__ import annotations

import re

from .engine import Assistant
from .protocol import BadToolCall, parse_tool_call

_NOTE_LINE_RE = re.compile(r"^#(\d+)\s+\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\]\s+(.*)$")
_NOTE_TAGS_RE = re.compile(r"^(.*)\s+\(tags:\s+([^\n]+)\)$", re.S)
_TOOL_RESULT_RE = re.compile(r"^\[tool result: [^\]]+\]\n(.*)\n\[end of tool result\]", re.S)


def _split_tags(note: dict) -> None:
    m = _NOTE_TAGS_RE.match(note["text"])
    if m:
        note["text"] = m.group(1)
        note["tags"] = m.group(2).strip()


def parse_notes_output(raw: str) -> list[dict]:
    """Parse formatted lines returned by the MCP notes server into structured dicts."""
    lines = (raw or "").splitlines()
    if not lines or lines[0].startswith(("No notes", "ERROR:")):
        return []
    notes: list[dict] = []
    current: dict | None = None
    for line in lines[1:]:
        m = _NOTE_LINE_RE.match(line)
        if m:
            if current:
                _split_tags(current)
                notes.append(current)
            current = {"id": int(m.group(1)), "created_at": m.group(2), "text": m.group(3), "tags": ""}
        elif current is not None:
            current["text"] += "\n" + line
    if current:
        _split_tags(current)
        notes.append(current)
    notes.sort(key=lambda note: (-note["id"], note["created_at"]), reverse=False)
    return notes


def context_snapshot(a: Assistant) -> dict:
    """Summarize current context usage, budget, and rolling summary."""
    used, total = a.context_usage()
    return {
        "used": used,
        "budget": a.settings.history_budget,
        "num_ctx": total,
        "exchanges": len(a.memory.exchanges),
        "summary": a.memory.summary,
    }


def history_messages(a: Assistant) -> list[dict]:
    """Flatten stored exchanges into UI-friendly user/assistant messages with tool traces."""
    out: list[dict] = []
    for ex in a.memory.exchanges:
        user_text: str | None = None
        assistant_text: str | None = None
        pending_call: dict | None = None
        tool_calls: list[dict] = []
        for m in ex:
            kind = m.get("kind")
            content = m.get("content", "")
            if kind == "user":
                user_text = content
            elif kind == "tool_call":
                try:
                    call = parse_tool_call(content)
                except BadToolCall:
                    call = None
                pending_call = {"name": call.name, "arguments": call.arguments} if call else None
            elif kind == "tool_result":
                rm = _TOOL_RESULT_RE.match(content)
                result_text = rm.group(1) if rm else content
                if pending_call:
                    tool_calls.append({**pending_call, "result": result_text})
                    pending_call = None
                elif m.get("tool") and m.get("tool") != "?":
                    tool_calls.append({"name": m["tool"], "arguments": {}, "result": result_text})
            elif kind == "assistant":
                assistant_text = content
        if user_text is not None:
            out.append({"role": "user", "text": user_text})
        if assistant_text is not None:
            out.append({"role": "assistant", "text": assistant_text, "tool_calls": tool_calls})
    return out
