"""Real MCP round trip: spawn the server over stdio, call its tools."""
import asyncio

from assistant.mcp_client import MCPToolbox
from assistant.ui_helpers import parse_notes_output


def run(coro):
    return asyncio.run(coro)


def test_parse_notes_output_sorts_newest_first():
    raw = (
        "3 note(s) in total:\n"
        "#1 [2026-12-23 09:00] First\n"
        "#3 [2026-12-23 11:00] Third\n"
        "#2 [2026-12-23 10:00] Second"
    )
    assert [note["id"] for note in parse_notes_output(raw)] == [3, 2, 1]


def test_tools_discovered_and_notes_survive_restart(tmp_path):
    env = {"NOTES_DB": str(tmp_path / "notes.db")}

    async def first_session():
        async with MCPToolbox(env=env) as tb:
            assert {t.name for t in tb.tools} == {"save_note", "list_notes", "search_notes", "delete_note"}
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
            preview = await tb.call("delete_note", {"note_id": 1, "confirmed": False})
            assert preview.startswith("CONFIRMATION REQUIRED")
            assert "oat milk" in await tb.call("list_notes", {})
            deleted = await tb.call("delete_note", {"note_id": 1, "confirmed": True})
            assert deleted.startswith("Deleted note #1")
            assert "oat milk" not in await tb.call("list_notes", {})

    run(first_session())
    run(second_session())
