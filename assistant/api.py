"""Bonus: let other programs talk to the assistant over HTTP.

    python -m assistant.api                  # http://127.0.0.1:8000  (this PC only)
    python -m assistant.api --host 0.0.0.0   # reachable from your network
    set ASSISTANT_TOKEN=secret               # (PowerShell: $env:ASSISTANT_TOKEN="secret")
                                             # -> clients must send  Authorization: Bearer secret

Endpoints: GET / (web UI), GET /health, GET /state, GET /ollama-status,
GET/POST /settings, POST /chat, POST /chat/stream, POST /reset, GET/POST /notes.
One shared conversation; requests are processed one at a time (the model is
the bottleneck on a laptop anyway).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .engine import Assistant
from .llm import DEFAULT_MODEL, LLMError, OllamaLLM
from .mcp_client import ROOT, MCPToolbox
from .settings import CREATIVITY_PRESETS, Settings
from .ui_helpers import (
    context_snapshot as _context_snapshot,
    history_messages as _history_messages,
    parse_notes_output as _parse_notes,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatIn(BaseModel):
    message: str


class SettingsIn(BaseModel):
    temperature: float | None = None
    memory: str | None = None       # short | medium | long | <tokens>
    preset: str | None = None       # precise | balanced | creative


class NoteIn(BaseModel):
    text: str
    tags: str = ""


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    llm=None,
    data_dir: Path | None = None,
    model: str | None = None,
    fresh: bool = False,
) -> FastAPI:
    data_dir = Path(data_dir or ROOT / "data")
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with MCPToolbox(env={"NOTES_DB": str(data_dir / "notes.db")}) as tb:
            a = Assistant(llm or OllamaLLM(model or DEFAULT_MODEL), tb, Settings(),
                          session_path=data_dir / "api_session.json")
            if not fresh:
                a.load()
            state["assistant"], state["lock"] = a, asyncio.Lock()
            yield

    app = FastAPI(title="Gemma notes assistant", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "null",
        ],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def auth(authorization: str | None = Header(default=None)):
        token = os.environ.get("ASSISTANT_TOKEN")
        if token and authorization != f"Bearer {token}":
            raise HTTPException(401, "missing or wrong bearer token")

    @app.get("/", include_in_schema=False)
    async def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(404, "Web UI assets not found")
        return FileResponse(index_file, headers={"Cache-Control": "no-store"})

    @app.get("/health")
    async def health():
        a: Assistant = state["assistant"]
        return {"ok": True, "model": a.llm.model, "tools": [t.name for t in a.toolbox.tools]}

    @app.get("/state", dependencies=[Depends(auth)])
    async def get_state():
        a: Assistant = state["assistant"]
        tools = [
            {
                "name": t.name,
                "description": (t.description or "").strip().splitlines()[0] if t.description else "",
            }
            for t in (a.toolbox.tools if a.toolbox else [])
        ]
        return {
            "model": a.llm.model,
            "tools": tools,
            "settings": a.settings.to_dict(),
            "context": _context_snapshot(a),
            "messages": _history_messages(a),
        }

    @app.get("/ollama-status", dependencies=[Depends(auth)])
    async def ollama_status():
        a: Assistant = state["assistant"]
        if not isinstance(a.llm, OllamaLLM):
            return {"reachable": True, "model_installed": True, "model": a.llm.model, "installed_models": [a.llm.model]}
        try:
            names = await a.llm.installed_models()
        except LLMError as e:
            return {"reachable": False, "model_installed": False, "model": a.llm.model, "error": str(e)}
        wanted = a.llm.model if ":" in a.llm.model else a.llm.model + ":latest"
        return {
            "reachable": True,
            "model_installed": wanted in names,
            "model": a.llm.model,
            "installed_models": names,
        }

    @app.get("/settings", dependencies=[Depends(auth)])
    async def get_settings():
        return state["assistant"].settings.to_dict()

    @app.post("/settings", dependencies=[Depends(auth)])
    async def set_settings(body: SettingsIn):
        s = state["assistant"].settings
        try:
            if body.preset:
                s.apply_preset(body.preset)
            if body.temperature is not None:
                s.set_temperature(body.temperature)
            if body.memory:
                s.set_memory(body.memory)
        except (KeyError, ValueError):
            raise HTTPException(422, f"bad value; presets: {list(CREATIVITY_PRESETS)}")
        state["assistant"].save()
        return s.to_dict()

    @app.post("/chat", dependencies=[Depends(auth)])
    async def chat(body: ChatIn):
        async with state["lock"]:
            try:
                reply = await state["assistant"].respond(body.message)
            except LLMError as e:
                raise HTTPException(503, str(e))
        return {"reply": reply.text, "tool_calls": reply.tool_calls}

    @app.post("/chat/stream", dependencies=[Depends(auth)])
    async def chat_stream(body: ChatIn):
        if not body.message.strip():
            raise HTTPException(422, "message cannot be empty")
        a: Assistant = state["assistant"]

        async def events():
            queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

            def on_token(piece: str) -> None:
                queue.put_nowait(("token", {"text": piece}))

            def on_event(kind: str, data) -> None:
                if kind == "tool_call":
                    queue.put_nowait(("tool_call", {"name": data.name, "arguments": data.arguments}))
                elif kind == "tool_result":
                    call, result = data
                    queue.put_nowait(("tool_result", {"name": call.name, "result": result}))
                elif kind == "tool_error":
                    queue.put_nowait(("tool_error", {"error": str(data)}))
                elif kind == "compact":
                    queue.put_nowait(("compact", dict(data)))
                elif kind == "truncated":
                    queue.put_nowait(("truncated", {"limit": data}))

            async with state["lock"]:
                task = asyncio.create_task(a.respond(body.message, on_token=on_token, on_event=on_event))
                task.add_done_callback(lambda _t: queue.put_nowait(None))
                try:
                    while True:
                        item = await queue.get()
                        if item is None:
                            break
                        ev, payload = item
                        yield _sse(ev, payload)
                    reply = await task
                    yield _sse("done", {
                        "reply": reply.text,
                        "tool_calls": reply.tool_calls,
                        "stats": reply.stats,
                        "context": _context_snapshot(a),
                    })
                except LLMError as e:
                    yield _sse("error", {"message": str(e)})
                except Exception as e:
                    yield _sse("error", {"message": f"Unexpected error: {e}"})
                except asyncio.CancelledError:
                    raise
                finally:
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except BaseException:
                            pass

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/reset", dependencies=[Depends(auth)])
    async def reset():
        async with state["lock"]:
            state["assistant"].reset()
        return {"ok": True}

    @app.get("/notes", dependencies=[Depends(auth)])
    async def list_or_search_notes(q: str = ""):
        a: Assistant = state["assistant"]
        if not a.toolbox:
            return {"notes": [], "raw": "", "query": q}
        query = q.strip()
        if query:
            raw = await a.toolbox.call("search_notes", {"keyword": query})
        else:
            raw = await a.toolbox.call("list_notes", {"limit": 100})
        return {"notes": _parse_notes(raw), "raw": raw, "query": query}

    @app.post("/notes", dependencies=[Depends(auth)])
    async def add_note(body: NoteIn):
        a: Assistant = state["assistant"]
        if not a.toolbox:
            raise HTTPException(503, "MCP notes server unavailable")
        res = await a.toolbox.call("save_note", {"text": body.text, "tags": body.tags})
        if res.startswith("ERROR:"):
            raise HTTPException(400, res)
        return {"ok": True, "message": res}

    return app


def main() -> None:
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()
    if args.host != "127.0.0.1" and not os.environ.get("ASSISTANT_TOKEN"):
        print("WARNING: listening beyond localhost without ASSISTANT_TOKEN - anyone on your network can use it.")
    uvicorn.run(create_app(model=args.model, data_dir=Path(args.data_dir), fresh=args.fresh),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
