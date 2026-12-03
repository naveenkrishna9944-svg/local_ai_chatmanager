"""Our side of MCP: start the notes server, discover its tools, call them."""
from __future__ import annotations

import asyncio
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .protocol import ToolSpec

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SERVER = ROOT / "notes_server" / "server.py"


class MCPToolbox:
    """Async context manager. Spawns an MCP server as a child process (stdio)
    and exposes `tools` (discovered, not hard-coded) and `call()`."""

    def __init__(self, server_script: Path = DEFAULT_SERVER, env: dict | None = None):
        self._params = StdioServerParameters(
            command=sys.executable, args=[str(server_script)], env=env
        )
        self._stack = AsyncExitStack()
        self._session: ClientSession | None = None
        self.tools: list[ToolSpec] = []

    async def __aenter__(self) -> "MCPToolbox":
        try:
            read, write = await self._stack.enter_async_context(stdio_client(self._params))
            self._session = await self._stack.enter_async_context(ClientSession(read, write))
            await self._session.initialize()
            listed = await self._session.list_tools()
        except BaseException:
            await self._stack.aclose()
            raise
        self.tools = [ToolSpec(t.name, t.description or "", t.inputSchema) for t in listed.tools]
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    def spec(self, name: str) -> ToolSpec | None:
        return next((t for t in self.tools if t.name == name), None)

    async def call(self, name: str, arguments: dict, timeout: float = 30) -> str:
        assert self._session, "toolbox not started"
        res = await asyncio.wait_for(self._session.call_tool(name, arguments), timeout)
        text = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
        return f"ERROR: {text}" if res.isError else text
