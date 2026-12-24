from fastapi.testclient import TestClient

from assistant.api import _parse_notes, create_app
from fakes import FakeLLM


def test_chat_settings_auth_and_persistence(tmp_path, monkeypatch):
    llm = FakeLLM(['```tool\n{"name": "save_note", "arguments": {"text": "api note"}}\n```', "Saved via API."])
    app = create_app(llm=llm, data_dir=tmp_path)
    with TestClient(app) as c:
        assert c.get("/health").json()["tools"] == ["save_note", "list_notes", "search_notes", "delete_note"]
        r = c.post("/chat", json={"message": "remember api note"})
        assert r.json()["reply"] == "Saved via API." and r.json()["tool_calls"][0]["name"] == "save_note"
        assert c.post("/settings", json={"preset": "creative", "memory": "long"}).json()["num_ctx"] == 8192
        assert c.post("/settings", json={"preset": "wild"}).status_code == 422
        monkeypatch.setenv("ASSISTANT_TOKEN", "s3cret")
        assert c.post("/chat", json={"message": "x"}).status_code == 401
        assert c.get("/state").status_code == 401
        assert c.get("/notes").status_code == 401
        assert c.get("/").status_code == 200  # UI shell loads so browser can prompt for token
        assert c.get("/settings", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    # the note written through the API is in the same SQLite file the CLI uses
    import sqlite3
    assert sqlite3.connect(tmp_path / "notes.db").execute("select text from notes").fetchall() == [("api note",)]


def test_web_ui_state_notes_and_sse_stream(tmp_path):
    llm = FakeLLM([
        '```tool\n{"name": "save_note", "arguments": {"text": "locker code is 4821", "tags": "home"}}\n```',
        "Saved your locker code.",
    ])
    app = create_app(llm=llm, data_dir=tmp_path)
    with TestClient(app) as c:
        home = c.get("/")
        assert home.status_code == 200 and "Gemma Notes" in home.text
        assert c.get("/static/styles.css").status_code == 200
        assert c.get("/static/app.js").status_code == 200

        # Empty message rejected
        assert c.post("/chat/stream", json={"message": "   "}).status_code == 422

        # Stream chat with a tool call
        with c.stream("POST", "/chat/stream", json={"message": "remember locker code is 4821"}) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
        assert "event: tool_call" in body
        assert "event: tool_result" in body
        assert "event: token" in body
        assert "event: done" in body
        assert "Saved your locker code." in body

        # State restores history and tool trace
        st = c.get("/state").json()
        assert st["model"] == "fake"
        assert len(st["messages"]) == 2
        assert st["messages"][0] == {"role": "user", "text": "remember locker code is 4821"}
        assert st["messages"][1]["role"] == "assistant"
        assert st["messages"][1]["tool_calls"][0]["name"] == "save_note"

        # Notes API lists, adds, and searches via MCP
        notes = c.get("/notes").json()["notes"]
        assert len(notes) == 1
        assert notes[0]["text"] == "locker code is 4821"
        assert notes[0]["tags"] == "home"

        added = c.post("/notes", json={"text": "buy oat milk", "tags": "groceries"})
        assert added.status_code == 200 and added.json()["ok"] is True
        assert c.post("/notes", json={"text": "   "}).status_code == 400

        found = c.get("/notes", params={"q": "oat"}).json()["notes"]
        assert len(found) == 1 and found[0]["text"] == "buy oat milk"

        # Reset clears chat messages but keeps notes
        assert c.post("/reset").json()["ok"] is True
        assert c.get("/state").json()["messages"] == []
        assert len(c.get("/notes").json()["notes"]) == 2


def test_parse_notes_handles_multiline_and_tags():
    raw = (
        "2 note(s) in total:\n"
        "#2 [2026-12-03 14:30] line one\nline two (tags: work, urgent)\n"
        "#1 [2026-12-03 14:00] plain note"
    )
    parsed = _parse_notes(raw)
    assert parsed == [
        {"id": 2, "created_at": "2026-12-03 14:30", "text": "line one\nline two", "tags": "work, urgent"},
        {"id": 1, "created_at": "2026-12-03 14:00", "text": "plain note", "tags": ""},
    ]
    assert _parse_notes("No notes saved yet.") == []

