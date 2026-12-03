"""Keeping long conversations inside a small model's context window.

The model can only read `num_ctx` tokens per request. Everything we send must
fit, so before each request we check a budget and, if over, shrink history in
three stages, cheapest first:

  1. STUB   - bulky tool outputs of older exchanges become a one-line stub.
  2. SUMMARISE - the oldest whole exchanges are removed and folded into a
                 rolling summary (written by the model itself).
  3. CAP    - the summary has a size cap; if it grows past it, its oldest
                 part is cut.

What is always kept: the system prompt (with tool list), the rolling summary,
and the most recent exchange. We shrink to 60% of the budget (not just under
100%) so compaction runs every few turns, not on every turn - each summary
costs one extra model call, which is slow on a CPU laptop.

What survives a restart: the summary and the retained exchanges are written to
data/session.json; notes live in SQLite via the MCP server.

An "exchange" = one user message + any tool call/result pairs + the final
assistant answer. Dropping whole exchanges keeps user/assistant alternation
valid, which Gemma's chat template requires.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# Conservative: English text averages ~4 chars/token for Gemma's tokenizer;
# assuming 3 means we over-estimate and stay safely under the real limit.
CHARS_PER_TOKEN = 3.0
MSG_OVERHEAD = 6
TARGET_RATIO = 0.60      # compact down to this share of the budget
SUMMARY_CAP_RATIO = 0.20  # summary may use at most this share of the budget


def est_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + MSG_OVERHEAD


class ConversationMemory:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.summary = ""
        self.exchanges: list[list[dict]] = []

    # ------------------------------------------------------------------
    def build(self, system_text: str) -> list[dict]:
        """The exact message list sent to the model."""
        system = system_text
        if self.summary:
            system += (
                "\n\nSummary of the earlier conversation (older messages were "
                "removed to save space):\n" + self.summary
            )
        msgs = [{"role": "system", "content": system}]
        for ex in self.exchanges:
            msgs.extend({"role": m["role"], "content": m["content"]} for m in ex)
        return msgs

    def tokens(self, system_text: str) -> int:
        return sum(est_tokens(m["content"]) for m in self.build(system_text))

    # ------------------------------------------------------------------
    async def compact(self, system_text: str, budget: int, summarizer=None) -> dict | None:
        """Shrink history if over budget. Returns info about what happened, or
        None if nothing was needed. `summarizer(old_summary, dropped_exchanges)`
        is an async function returning the new summary (None = just drop)."""
        if self.tokens(system_text) <= budget:
            return None
        info = {"stubbed": 0, "dropped": 0, "summarised": False}

        # Stage 1: stub old tool results (never the latest exchange).
        for ex in self.exchanges[:-1]:
            for m in ex:
                if m["kind"] == "tool_result" and not m.get("stubbed"):
                    m["content"] = f"[tool result: {m.get('tool', '?')} - output removed to save space]"
                    m["stubbed"] = True
                    info["stubbed"] += 1
        if self.tokens(system_text) <= budget:
            return info

        # Stage 2: drop oldest whole exchanges, then summarise them.
        target = int(budget * TARGET_RATIO)
        dropped: list[list[dict]] = []
        while len(self.exchanges) > 1 and self.tokens(system_text) > target:
            dropped.append(self.exchanges.pop(0))
        info["dropped"] = len(dropped)
        if dropped and summarizer:
            new_summary = await summarizer(self.summary, dropped)
            if new_summary:
                self.summary = new_summary
                info["summarised"] = True

        # Stage 3: cap the summary (keep the newest part).
        cap_chars = int(budget * SUMMARY_CAP_RATIO * CHARS_PER_TOKEN)
        if len(self.summary) > cap_chars:
            self.summary = "..." + self.summary[-cap_chars:]
        return info

    # ------------------------------------------------------------------
    def clear(self) -> None:
        self.summary = ""
        self.exchanges = []

    def to_dict(self) -> dict:
        return {"summary": self.summary, "exchanges": self.exchanges}

    def load_dict(self, data: dict) -> None:
        self.summary = data.get("summary", "")
        self.exchanges = data.get("exchanges", [])


def render_transcript(exchanges: list[list[dict]], max_tool_chars: int = 300) -> str:
    """Plain text version of exchanges, used as input to the summariser."""
    lines = []
    for ex in exchanges:
        for m in ex:
            if m["kind"] == "user":
                lines.append(f"User: {m['content']}")
            elif m["kind"] == "assistant":
                lines.append(f"Assistant: {m['content']}")
            elif m["kind"] == "tool_result":
                lines.append(f"(tool {m.get('tool', '?')} returned: {m['content'][:max_tool_chars]})")
            # tool_call JSON is mechanics, not content: skipped
    return "\n".join(lines)


def atomic_write_json(path: Path, data: dict) -> None:
    """Write via temp file + rename so a crash can't leave a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
