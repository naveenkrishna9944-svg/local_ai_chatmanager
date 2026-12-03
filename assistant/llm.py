"""Minimal client for a local Ollama server (plain HTTP, no framework)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import httpx

DEFAULT_MODEL = os.environ.get("GEMMA_MODEL", "gemma3n:e2b")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")


class LLMError(Exception):
    pass


@dataclass
class ChatResult:
    text: str
    stats: dict = field(default_factory=dict)

    @property
    def tokens_per_second(self) -> float | None:
        n, ns = self.stats.get("eval_count"), self.stats.get("eval_duration")
        return round(n / (ns / 1e9), 1) if n and ns else None


class OllamaLLM:
    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST,
                 keep_alive: str = "30m", think: bool | None = None):
        self.model = model
        self.host = host.rstrip("/")
        self.keep_alive = keep_alive
        # Gemma 4 can emit separate "thinking" text; switch it off for speed
        # and so the reply always lands in `content`.
        self.think = False if think is None and "gemma4" in model else think

    async def chat(self, messages: list[dict], options: dict, on_token=None) -> ChatResult:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": options,
            "keep_alive": self.keep_alive,
        }
        if self.think is not None:
            body["think"] = self.think
        parts: list[str] = []
        stats: dict = {}
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5)) as client:
                async with client.stream("POST", f"{self.host}/api/chat", json=body) as r:
                    if r.status_code != 200:
                        detail = (await r.aread()).decode("utf-8", "replace")
                        raise LLMError(f"Ollama returned {r.status_code}: {detail[:300]}")
                    async for line in r.aiter_lines():
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        if "error" in data:
                            raise LLMError(data["error"])
                        piece = data.get("message", {}).get("content", "")
                        if piece:
                            parts.append(piece)
                            if on_token:
                                on_token(piece)
                        if data.get("done"):
                            stats = {k: v for k, v in data.items() if k.endswith(("_count", "_duration"))}
        except httpx.ConnectError:
            raise LLMError(f"Cannot reach Ollama at {self.host}. Is it running? (start the Ollama app)")
        return ChatResult("".join(parts), stats)

    async def installed_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=5) as c:
                r = await c.get(f"{self.host}/api/tags")
                r.raise_for_status()
                return [m["name"] for m in r.json().get("models", [])]
        except httpx.HTTPError:
            raise LLMError(f"Cannot reach Ollama at {self.host}. Is it running?")

    async def loaded_models(self) -> list[dict]:
        """What Ollama currently holds in memory (/api/ps): used by the benchmark."""
        async with httpx.AsyncClient(timeout=5) as c:
            r = await c.get(f"{self.host}/api/ps")
            r.raise_for_status()
            return r.json().get("models", [])

    async def ensure_model(self) -> None:
        names = await self.installed_models()
        wanted = self.model if ":" in self.model else self.model + ":latest"
        if wanted not in names:
            raise LLMError(f"Model '{self.model}' is not installed. Run:  ollama pull {self.model}")


