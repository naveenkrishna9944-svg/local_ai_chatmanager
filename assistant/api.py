"""Bonus: let other programs talk to the assistant over HTTP.

    python -m assistant.api                  # http://127.0.0.1:8000  (this PC only)
    python -m assistant.api --host 0.0.0.0   # reachable from your network
    set ASSISTANT_TOKEN=secret               # (PowerShell: $env:ASSISTANT_TOKEN="secret")
                                             # -> clients must send  Authorization: Bearer secret

Endpoints: GET /health, GET/POST /settings, POST /chat, POST /reset.
One shared conversation; requests are processed one at a time (the model is
the bottleneck on a laptop anyway).
"""
from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from .engine import Assistant
from .llm import DEFAULT_MODEL, LLMError, OllamaLLM
from .mcp_client import ROOT, MCPToolbox
from .settings import CREATIVITY_PRESETS, Settings


class ChatIn(BaseModel):
    message: str


class SettingsIn(BaseModel):
    temperature: float | None = None
    memory: str | None = None       # short | medium | long | <tokens>
    preset: str | None = None       # precise | balanced | creative


def create_app(llm=None, data_dir: Path | None = None) -> FastAPI:
    data_dir = Path(data_dir or ROOT / "data")
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with MCPToolbox(env={"NOTES_DB": str(data_dir / "notes.db")}) as tb:
            a = Assistant(llm or OllamaLLM(DEFAULT_MODEL), tb, Settings(),
                          session_path=data_dir / "api_session.json")
            a.load()
            state["assistant"], state["lock"] = a, asyncio.Lock()
            yield

    app = FastAPI(title="Gemma notes assistant", lifespan=lifespan)

    def auth(authorization: str | None = Header(default=None)):
        token = os.environ.get("ASSISTANT_TOKEN")
        if token and authorization != f"Bearer {token}":
            raise HTTPException(401, "missing or wrong bearer token")

    @app.get("/health")
    async def health():
        a: Assistant = state["assistant"]
        return {"ok": True, "model": a.llm.model, "tools": [t.name for t in a.toolbox.tools]}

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

    @app.post("/reset", dependencies=[Depends(auth)])
    async def reset():
        async with state["lock"]:
            state["assistant"].reset()
        return {"ok": True}

    return app


def main() -> None:
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if args.host != "127.0.0.1" and not os.environ.get("ASSISTANT_TOKEN"):
        print("WARNING: listening beyond localhost without ASSISTANT_TOKEN - anyone on your network can use it.")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
