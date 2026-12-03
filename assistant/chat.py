"""Terminal chat.   Run:  python -m assistant.chat"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .engine import Assistant
from .llm import DEFAULT_MODEL, LLMError, OllamaLLM
from .mcp_client import ROOT, MCPToolbox
from .settings import CREATIVITY_PRESETS, Settings

HELP = """Commands:
  /preset precise|balanced|creative   how creative the model is (sets temperature + top_p)
  /temp <0-2>                         temperature directly (0 = same answer every time)
  /memory short|medium|long|<tokens>  context window: how much it can hold at once
  /settings                           show current settings and context usage
  /summary                            show the rolling summary of older conversation
  /tools                              list the tools discovered over MCP
  /reset                              forget the conversation (notes are kept)
  /help, /quit"""


def out(text: str = "", end: str = "\n") -> None:
    print(text, end=end, flush=True)


def show_settings(a: Assistant) -> None:
    s = a.settings
    used, total = a.context_usage()
    out(f"  model={a.llm.model}  temperature={s.temperature}  top_p={s.top_p}  num_ctx={s.num_ctx}")
    out(f"  context in use: ~{used}/{s.history_budget} tokens (budget), {len(a.memory.exchanges)} exchange(s) kept, "
        f"summary={'yes' if a.memory.summary else 'no'}")


def handle_command(a: Assistant, line: str) -> bool:
    """Returns False when the user wants to quit."""
    cmd, _, arg = line.partition(" ")
    arg = arg.strip()
    try:
        if cmd in ("/quit", "/exit"):
            return False
        elif cmd == "/help":
            out(HELP)
        elif cmd == "/preset" and arg in CREATIVITY_PRESETS:
            a.settings.apply_preset(arg)
            show_settings(a)
        elif cmd == "/temp" and arg:
            a.settings.set_temperature(float(arg))
            show_settings(a)
        elif cmd == "/memory" and arg:
            a.settings.set_memory(arg)
            out("  (a new window size makes Ollama reload the model: next reply is slower)")
            show_settings(a)
        elif cmd == "/settings":
            show_settings(a)
        elif cmd == "/summary":
            out(a.memory.summary or "  (no summary yet - older messages haven't been dropped)")
        elif cmd == "/tools":
            for t in (a.toolbox.tools if a.toolbox else []):
                out(f"  {t.name}: {t.description.splitlines()[0] if t.description else ''}")
        elif cmd == "/reset":
            a.reset()
            out("  conversation cleared (saved notes are untouched)")
        else:
            out("  unknown command or missing argument - try /help")
            return True
        a.save()
    except (ValueError, KeyError):
        out("  invalid value - try /help")
    return True


async def run(args) -> None:
    llm = OllamaLLM(model=args.model)
    try:
        await llm.ensure_model()
    except LLMError as e:
        out(f"Error: {e}")
        return

    data_dir = Path(args.data_dir)
    env = {"NOTES_DB": str(data_dir / "notes.db")}
    async with MCPToolbox(env=env) as toolbox:
        a = Assistant(llm, toolbox, Settings(), session_path=data_dir / "session.json")
        resumed = (not args.fresh) and a.load()
        out(f"Gemma notes assistant  |  model: {args.model}  |  tools via MCP: "
            f"{', '.join(t.name for t in toolbox.tools)}")
        out(f"{'Resumed previous conversation.' if resumed else 'New conversation.'}  Type /help for commands.\n")

        state = {"need_prefix": True}

        def on_token(piece: str) -> None:
            if state["need_prefix"]:
                out("assistant> ", end="")
                state["need_prefix"] = False
            out(piece, end="")

        def on_event(kind: str, data) -> None:
            if kind == "tool_call":
                out(f"  [tool] {data.name}({json.dumps(data.arguments, ensure_ascii=False)})")
            elif kind == "tool_result":
                first = data[1].splitlines()[0] if data[1] else ""
                out(f"  [result] {first[:100]}")
            elif kind == "tool_error":
                out(f"  [tool error] {data}")
            elif kind == "compact":
                what = []
                if data["stubbed"]:
                    what.append(f"shortened {data['stubbed']} old tool result(s)")
                if data["dropped"]:
                    what.append(f"{'summarised' if data['summarised'] else 'dropped'} {data['dropped']} old exchange(s)")
                out(f"  [memory] {', '.join(what) or 'compacted'}")
            elif kind == "truncated":
                out("  [memory] your message was too long and was truncated")
            state["need_prefix"] = True

        while True:
            try:
                line = (await asyncio.to_thread(input, "you> ")).strip()
            except (EOFError, KeyboardInterrupt):
                out()
                break
            if not line:
                continue
            if line.startswith("/"):
                if not handle_command(a, line):
                    break
                continue
            state["need_prefix"] = True
            try:
                reply = await a.respond(line, on_token=on_token, on_event=on_event)
            except LLMError as e:
                out(f"\n  [error] {e}")
                continue
            except KeyboardInterrupt:
                out("\n  (interrupted)")
                continue
            used, _ = a.context_usage()
            speed = _tps(reply.stats)
            speed_txt = f", {speed} tok/s" if speed else ""
            out(f"\n  (~{used}/{a.settings.num_ctx} ctx tokens{speed_txt})\n")
        a.save()


def _tps(stats: dict):
    n, ns = stats.get("eval_count"), stats.get("eval_duration")
    return round(n / (ns / 1e9), 1) if n and ns else None


def main() -> None:
    for stream in (sys.stdout, sys.stdin):          # Windows consoles: avoid cp1252 crashes
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Chat with a local Gemma model that can use MCP tools.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag (default: %(default)s)")
    p.add_argument("--data-dir", default=str(ROOT / "data"), help="where notes and the session are stored")
    p.add_argument("--fresh", action="store_true", help="ignore the saved conversation")
    try:
        asyncio.run(run(p.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
