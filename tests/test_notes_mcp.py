"""Real MCP round trip: spawn the server over stdio, call its tools."""
import asyncio

from assistant.mcp_client import MCPToolbox


def run(coro):
    return asyncio.run(coro)


def test_tools_discovered_and_notes_survive_restart(tmp_path):
    env = {"NOTES_DB": str(tmp_path / "notes.db")}

    async def first_session():
        async with MCPToolbox(env=env) as tb:
            assert {t.name for t in tb.tools} == {"save_note", "list_notes", "search_notes"}
            assert "saved" in (await tb.call("save_note", {"text": "Buy oat milk", "tags": "shopping"})).lower()
            await tb.call("save_note", {"text": "Dentist on Friday at 4pm"})

    async def second_session():          # a brand-new server process = a "restart"
        async with MCPToolbox(env=env) as tb:
            listing = await tb.call("list_notes", {})
            assert "2 note(s)" in listing and "oat milk" in listing and "Dentist" in listing
            hit = await tb.call("search_notes", {"keyword": "DENTIST"})   # case-insensitive
            assert "Dentist" in hit and "oat milk" not in hit
            assert "No notes match" in await tb.call("search_notes", {"keyword": "zebra"})
            multi = await tb.call("search_notes", {"keyword": "what milk friday"})
            assert "oat milk" in multi and "Dentist" in multi
            assert (await tb.call("save_note", {"text": "  "})).startswith("ERROR")

    run(first_session())
    run(second_session())
