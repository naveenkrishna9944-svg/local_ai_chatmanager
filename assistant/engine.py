"""The conversation logic, written by hand (no agent framework).

One call to respond():
  repeat up to MAX_TOOL_STEPS times:
     compact history if needed -> ask the model -> did it ask for a tool?
        yes: run it through MCP, add the result to the conversation, loop
        no : that text is the final answer
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .llm import LLMError, OllamaLLM
from .memory import (CHARS_PER_TOKEN, ConversationMemory, atomic_write_json,
                     render_transcript)
from .protocol import (BadToolCall, StreamFilter, ToolCall, build_system_prompt,
                       parse_tool_call, tool_error_message, tool_result_message)
from .settings import Settings

MAX_TOOL_STEPS = 3
MAX_TOOL_CHARS = 1500     # a tool result is clipped to this before the model sees it

SUMMARY_PROMPT = """You maintain the long-term memory of a chat between a user and an assistant.
Update the summary below with the new part of the conversation.

KEEP: the user's name, facts, preferences, decisions, numbers, dates, names, open tasks, and what notes were saved.
DROP: greetings, small talk, how tools work.
Write at most {max_words} words as short plain sentences. Output ONLY the updated summary.

Current summary:
{summary}

New conversation:
{transcript}

Updated summary:"""


@dataclass
class Reply:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class Assistant:
    def __init__(self, llm: OllamaLLM, toolbox=None, settings: Settings | None = None,
                 session_path: Path | None = None):
        self.llm = llm
        self.toolbox = toolbox
        self.settings = settings or Settings()
        self.memory = ConversationMemory()
        self.session_path = Path(session_path) if session_path else None
        self.last_stats: dict = {}
        self._pending_delete: int | None = None
        self._current_user_text = ""

    # ---- prompt / budget helpers --------------------------------------
    @property
    def system_prompt(self) -> str:
        return build_system_prompt(self.toolbox.tools if self.toolbox else [])

    def context_usage(self) -> tuple[int, int]:
        """(estimated prompt tokens, total window)"""
        return self.memory.tokens(self.system_prompt), self.settings.num_ctx

    # ---- persistence ---------------------------------------------------
    def save(self) -> None:
        if self.session_path:
            atomic_write_json(self.session_path, {
                "version": 1,
                "settings": self.settings.to_dict(),
                **self.memory.to_dict(),
            })

    def load(self) -> bool:
        if not (self.session_path and self.session_path.exists()):
            return False
        try:
            data = json.loads(self.session_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False  # corrupt file: start fresh rather than crash
        self.settings = Settings.from_dict(data.get("settings", {}))
        self.memory.load_dict(data)
        return True

    def reset(self) -> None:
        self.memory.clear()
        self._pending_delete = None
        self._current_user_text = ""
        self.save()

    # ---- summariser (the model summarises its own dropped history) -----
    async def _summarize(self, old_summary: str, dropped: list[list[dict]]) -> str | None:
        s = self.settings
        transcript = render_transcript(dropped)
        # the summary prompt must itself fit in the window: feed it in chunks
        max_chars = int(max(500, s.num_ctx - 900) * CHARS_PER_TOKEN)
        chunks = [transcript[i:i + max_chars] for i in range(0, len(transcript), max_chars)] or [""]
        max_words = max(60, int(s.history_budget * 0.2 * 0.75))
        summary = old_summary
        try:
            for chunk in chunks:
                prompt = SUMMARY_PROMPT.format(
                    max_words=max_words, summary=summary or "(empty)", transcript=chunk)
                res = await self.llm.chat(
                    [{"role": "user", "content": prompt}],
                    s.options(temperature=0.2, num_predict=min(400, s.num_ctx // 4)),
                )
                summary = res.text.strip() or summary
        except LLMError:
            return None  # summarising is best-effort; never break the chat
        return summary or None

    async def _compact(self, emit) -> None:
        info = await self.memory.compact(
            self.system_prompt, self.settings.history_budget,
            self._summarize if self.settings.summarize else None)
        if info:
            emit("compact", info)

    # ---- tools -----------------------------------------------------------
    @staticmethod
    def _explicit_delete_confirmation(text: str) -> bool:
        value = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
        if not value:
            return False
        if value in {"yes", "yep", "yeah", "sure", "correct", "confirmed", "confirm", "approved", "approve", "delete", "delete it", "go ahead", "do it"}:
            return True
        return bool(re.match(r"^(yes|yep|yeah|sure)\s+(please|delete|confirm|go ahead|do it)\b", value))

    @staticmethod
    def _explicit_delete_denial(text: str) -> bool:
        value = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
        return bool(re.match(r"^(no|nope|cancel|stop|never|do not|don't)\b", value))

    def _gate_delete(self, call: ToolCall) -> str | None:
        if call.name != "delete_note":
            return None
        note_id = call.arguments.get("note_id")
        try:
            note_id = int(note_id)
        except (TypeError, ValueError):
            return "ERROR: delete_note requires a positive integer note_id."
        if note_id < 1:
            return "ERROR: delete_note requires a positive integer note_id."

        if call.arguments.get("confirmed") is True:
            if self._pending_delete != note_id:
                return "ERROR: deletion not approved. Preview the note first and ask the user for explicit permission."
            if not self._explicit_delete_confirmation(self._current_user_text):
                return "ERROR: deletion not approved. Wait for the user to explicitly confirm."
            return None

        return None

    async def _run_tool(self, call: ToolCall) -> str:
        spec = self.toolbox.spec(call.name) if self.toolbox else None
        if spec is None:
            names = ", ".join(t.name for t in self.toolbox.tools) if self.toolbox else "none"
            return f"ERROR: unknown tool '{call.name}'. Available tools: {names}."
        missing = [r for r in spec.schema.get("required", []) if r not in call.arguments]
        if missing:
            return f"ERROR: missing argument(s): {', '.join(missing)}."
        gate_error = self._gate_delete(call)
        if gate_error:
            return gate_error
        try:
            result = await self.toolbox.call(call.name, call.arguments)
        except Exception as e:  # tool failure goes back to the model, not a crash
            result = f"ERROR: tool failed: {e}"
        if call.name == "delete_note" and call.arguments.get("confirmed") is not True:
            note_id = call.arguments.get("note_id")
            if isinstance(result, str) and result.startswith("CONFIRMATION REQUIRED"):
                try:
                    self._pending_delete = int(note_id)
                except (TypeError, ValueError):
                    pass
        if call.name == "delete_note" and call.arguments.get("confirmed") is True:
            if isinstance(result, str) and result.startswith("Deleted note"):
                self._pending_delete = None
        if len(result) > MAX_TOOL_CHARS:
            result = result[:MAX_TOOL_CHARS] + "\n[...output clipped]"
        return result

    # ---- the main entry point ---------------------------------------------
    async def respond(self, user_text: str, on_token=None, on_event=None) -> Reply:
        emit = on_event or (lambda *a: None)
        self._current_user_text = user_text
        if self._pending_delete is not None:
            if self._explicit_delete_denial(user_text):
                self._pending_delete = None
        # a single giant paste must not blow the window on its own
        limit = int(self.settings.history_budget * 0.5 * CHARS_PER_TOKEN)
        if len(user_text) > limit:
            user_text = user_text[:limit] + " [message truncated to fit memory]"
            emit("truncated", limit)

        ex = [{"role": "user", "content": user_text, "kind": "user"}]
        self.memory.exchanges.append(ex)
        trace: list[dict] = []
        final, stats = "", {}
        try:
            for step in range(MAX_TOOL_STEPS + 1):
                allow_tools = step < MAX_TOOL_STEPS
                await self._compact(emit)
                flt = StreamFilter(on_token) if on_token else None
                res = await self.llm.chat(
                    self.memory.build(self.system_prompt), self.settings.options(),
                    flt.feed if flt else None)
                text, stats = res.text.strip(), res.stats

                call, problem = None, None
                if allow_tools:
                    try:
                        call = parse_tool_call(text)
                    except BadToolCall as e:
                        problem = str(e)
                if call is None and problem is None:      # normal answer
                    if flt:
                        flt.flush_rest()
                    final = text or "(the model returned an empty reply)"
                    ex.append({"role": "assistant", "content": final, "kind": "assistant"})
                    break

                ex.append({"role": "assistant", "content": text, "kind": "tool_call"})
                last_chance = step == MAX_TOOL_STEPS - 1
                if problem:
                    emit("tool_error", problem)
                    ex.append({"role": "user", "content": tool_error_message(problem),
                               "kind": "tool_result", "tool": "?"})
                else:
                    emit("tool_call", call)
                    result = await self._run_tool(call)
                    emit("tool_result", (call, result))
                    trace.append({"name": call.name, "arguments": call.arguments, "result": result})
                    ex.append({"role": "user", "content": tool_result_message(call.name, result, last_chance),
                               "kind": "tool_result", "tool": call.name})
        except BaseException:
            # leave history valid: drop the unfinished exchange
            if ex in self.memory.exchanges:
                self.memory.exchanges.remove(ex)
            raise
        self.last_stats = stats
        self.save()
        return Reply(final, trace, stats)
