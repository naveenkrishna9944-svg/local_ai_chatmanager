from fastapi.testclient import TestClient

from assistant.api import create_app
from fakes import FakeLLM


def test_chat_settings_auth_and_persistence(tmp_path, monkeypatch):
    llm = FakeLLM(['```tool\n{"name": "save_note", "arguments": {"text": "api note"}}\n```', "Saved via API."])
    app = create_app(llm=llm, data_dir=tmp_path)
    with TestClient(app) as c:
        assert c.get("/health").json()["tools"] == ["save_note", "list_notes", "search_notes"]
        r = c.post("/chat", json={"message": "remember api note"})
        assert r.json()["reply"] == "Saved via API." and r.json()["tool_calls"][0]["name"] == "save_note"
        assert c.post("/settings", json={"preset": "creative", "memory": "long"}).json()["num_ctx"] == 8192
        assert c.post("/settings", json={"preset": "wild"}).status_code == 422
        monkeypatch.setenv("ASSISTANT_TOKEN", "s3cret")
        assert c.post("/chat", json={"message": "x"}).status_code == 401
        assert c.get("/settings", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    # the note written through the API is in the same SQLite file the CLI uses
    import sqlite3
    assert sqlite3.connect(tmp_path / "notes.db").execute("select text from notes").fetchall() == [("api note",)]
