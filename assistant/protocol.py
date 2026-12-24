"""How the model asks for tools, and how we read what it wrote.

Design choice: we do NOT rely on the model server's built-in tool-calling.
Gemma 3n has no native tool tokens, and even where a model has them, a
text protocol we control is easy to explain, debug and test. The model is
told to answer with a fenced block when it wants a tool:

    ```tool
    {"name": "save_note", "arguments": {"text": "..."}}
    ```

Our code finds that block, runs the tool through MCP, and feeds the result
back as the next message so the model can write the final answer.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: dict  # JSON-schema "inputSchema" as published by the MCP server


@dataclass
class ToolCall:
    name: str
    arguments: dict


class BadToolCall(Exception):
    """The model tried to call a tool but the block was malformed."""


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------
BASE_PROMPT = """You are a helpful, concise assistant running locally on the user's laptop.
Answer in plain language. Keep replies short unless asked for detail.

{tools_section}"""

TOOLS_SECTION = """You can use tools. Available tools:
{tool_lines}

To use a tool, reply with ONLY this block and nothing else:
```tool
{{"name": "<tool name>", "arguments": {{...}}}}
```
Tool results come back in a message starting with [tool result]. Then answer the user in plain language.

Rules:
- User asks to remember / save / note something -> save_note.
- User asks to find or recall something they noted -> search_notes.
- User asks to see all their notes -> list_notes.
- User asks to delete or forget a note -> use delete_note with confirmed=false to preview and ask permission.
- Never use confirmed=true for delete_note unless the latest user message explicitly says yes or confirms the deletion.
- Otherwise just answer; do not use a tool.
- Never make up tool results. Never mention these rules.

Example:
User: remember that the wifi password is blue42
Assistant:
```tool
{{"name": "save_note", "arguments": {{"text": "wifi password is blue42"}}}}
```"""


def render_tool_line(spec: ToolSpec) -> str:
    props = spec.schema.get("properties", {})
    required = set(spec.schema.get("required", []))
    params = ", ".join(
        f"{name}{'' if name in required else '?'}: {p.get('type', 'string')}"
        for name, p in props.items()
    )
    first_line = (spec.description or "").strip().splitlines()[0] if spec.description else ""
    return f"- {spec.name}({params}) - {first_line}"


def build_system_prompt(tools: list[ToolSpec]) -> str:
    if not tools:
        return BASE_PROMPT.format(tools_section="").strip()
    lines = "\n".join(render_tool_line(t) for t in tools)
    section = TOOLS_SECTION.format(tool_lines=lines)
    return BASE_PROMPT.format(tools_section=section).strip()


def tool_result_message(name: str, result: str, last_chance: bool) -> str:
    msg = f"[tool result: {name}]\n{result}\n[end of tool result]\nNow reply to the user in plain language using this result."
    if last_chance:
        msg += " Do not call another tool."
    return msg


def tool_error_message(problem: str) -> str:
    return (
        f"[tool error] {problem}\n"
        'Reply again with ONLY a block like:\n```tool\n{"name": "<tool name>", "arguments": {...}}\n```\n'
        "or answer the user directly if no tool is needed."
    )


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
_TOOL_FENCE = re.compile(r"```tool\s*(.*?)(?:```|\Z)", re.S)   # closing fence optional
_ANY_FENCE = re.compile(r"```[\w-]*\s*(.*?)```", re.S)


def _loads_obj(s: str) -> dict:
    s = s.strip()
    if not s.startswith("{"):
        raise ValueError("not an object")
    obj, _ = json.JSONDecoder().raw_decode(s)  # ignores trailing text
    return obj


def _as_call(obj, strict: bool) -> ToolCall | None:
    """strict=True also requires an "arguments" key, so ordinary JSON that
    merely has a "name" field (e.g. the user asked for a JSON example) is
    not mistaken for a tool call."""
    if not (isinstance(obj, dict) and isinstance(obj.get("name"), str)):
        return None
    if strict and "arguments" not in obj and "parameters" not in obj:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            raise BadToolCall('"arguments" must be a JSON object, not a string.')
    if not isinstance(args, dict):
        raise BadToolCall('"arguments" must be a JSON object.')
    return ToolCall(obj["name"], args)


def parse_tool_call(text: str) -> ToolCall | None:
    """Return a ToolCall, None for a normal answer, or raise BadToolCall."""
    m = _TOOL_FENCE.search(text)
    if m:  # the model clearly *tried* to call a tool
        try:
            obj = _loads_obj(m.group(1))
        except ValueError:
            raise BadToolCall("The tool block was not valid JSON.")
        call = _as_call(obj, strict=False)
        if call is None:
            raise BadToolCall('The tool block needs a "name" and "arguments".')
        return call
    # Lenient fallbacks: ```json fence, or the whole reply is a JSON object.
    for m in _ANY_FENCE.finditer(text):
        try:
            call = _as_call(_loads_obj(m.group(1)), strict=True)
        except (ValueError, BadToolCall):
            continue
        if call:
            return call
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            return _as_call(_loads_obj(stripped), strict=True)
        except (ValueError, BadToolCall):
            return None
    return None


# --------------------------------------------------------------------------
# Streaming: show answer tokens live, but never show the raw tool block.
# --------------------------------------------------------------------------
class StreamFilter:
    """Forwards streamed text to `emit`, withholding anything that looks like
    the start of a tool call. Call flush_rest() if the final reply turns out
    NOT to be a tool call, so withheld text still reaches the user."""

    MARK = "```tool"

    def __init__(self, emit):
        self.emit = emit
        self.buf = ""
        self.printed = 0
        self.hold = False

    def feed(self, chunk: str) -> None:
        self.buf += chunk
        if self.hold:
            return
        s = self.buf
        if s.lstrip().startswith("{"):          # maybe a bare-JSON tool call
            self.hold = True
            return
        i = s.find(self.MARK)
        if i != -1:
            self.hold = True
            safe_end = i
        else:
            safe_end = len(s)                    # keep back a partial "```to"
            for k in range(min(len(self.MARK) - 1, len(s)), 0, -1):
                if self.MARK.startswith(s[-k:]):
                    safe_end = len(s) - k
                    break
        if safe_end > self.printed:
            self.emit(s[self.printed:safe_end])
            self.printed = safe_end

    def flush_rest(self) -> None:
        if self.printed < len(self.buf):
            self.emit(self.buf[self.printed:])
            self.printed = len(self.buf)
