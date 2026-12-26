import queue
import sqlite3
import time
import tkinter as tk
import io

import pytest

from assistant.desktop import DesktopBackend, GemmaDesktopApp, _create_app_icon, _prepare_windows
from assistant.voice import VoiceController
from fakes import FakeLLM


def _drain(q: queue.Queue, expected_kinds: set[str], timeout: float = 5.0) -> list[tuple[str, object]]:
    import time

    events = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            item = q.get(timeout=0.05)
        except queue.Empty:
            if any(k in expected_kinds for k, _ in events):
                break
            continue
        events.append(item)
        if item[0] in expected_kinds:
            break
    return events


def test_desktop_backend_chat_notes_settings_and_reset(tmp_path):
    llm = FakeLLM([
        '```tool\n{"name": "save_note", "arguments": {"text": "desk code 99", "tags": "office"}}\n```',
        "Saved your desk code.",
    ])
    backend = DesktopBackend(llm=llm, data_dir=tmp_path)
    state = backend.start()
    try:
        assert state["model"] == "fake"
        assert [t["name"] for t in state["tools"]] == ["save_note", "list_notes", "search_notes", "delete_note"]

        backend.send_message("remember desk code 99")
        ev = _drain(backend.events, {"chat_done", "chat_error"})
        kinds = [k for k, _ in ev]
        assert "chat_tool_call" in kinds
        assert "chat_tool_result" in kinds
        assert "chat_token" in kinds
        done = dict(ev)["chat_done"]
        assert done["reply"] == "Saved your desk code."
        assert done["used_tools"] is True

        backend.add_note("milk and coffee", "groceries")
        ev_add = _drain(backend.events, {"note_added", "note_add_error"})
        assert ev_add[-1][0] == "note_added"

        backend.fetch_notes("coffee")
        ev_search = _drain(backend.events, {"notes_loaded"})
        notes = ev_search[-1][1]["notes"]
        assert len(notes) == 1 and notes[0]["text"] == "milk and coffee"

        backend.update_settings(preset="creative", memory="long")
        ev_set = _drain(backend.events, {"settings_updated"})
        assert ev_set[-1][1]["settings"]["num_ctx"] == 8192

        backend.reset_chat()
        ev_reset = _drain(backend.events, {"chat_reset"})
        assert ev_reset[-1][1]["context"]["exchanges"] == 0
        # notes survive chat reset
        assert sqlite3.connect(tmp_path / "notes.db").execute("select count(*) from notes").fetchone()[0] == 2
    finally:
        backend.shutdown()


def test_desktop_gui_smoke(tmp_path):
    llm = FakeLLM(["Hello from Gemma!"])
    backend = DesktopBackend(llm=llm, data_dir=tmp_path)
    state = backend.start()
    try:
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            pytest.skip(f"No display available for Tk GUI test: {exc}")
        app = GemmaDesktopApp(root, backend, state)
        assert app._app_icon is not None
        assert app.voice.stt_available() is (app.mic_btn.cget("text") == "Mic")
        assert app.voice.tts_available() is (app.voice_btn.cget("text") == "Voice on")
        root.update()
        app._toggle_theme()
        app._open_settings()
        root.update()
        app._toggle_talk()
        root.update()
        assert app._talk_visible is True
        assert app.talk_pane.grid_info()["row"] == 2
        assert app.talk_mic_btn.winfo_parent() == str(app.talk_orb_frame)
        app._toggle_talk()
        root.update()
        assert app._talk_visible is False
        app._submit_text("hi")
        for _ in range(80):
            root.update()
            if not app.streaming:
                break
            time.sleep(0.03)
        assert "Hello from Gemma!" in app.chat_text.get("1.0", "end")
        app._on_close()
    finally:
        backend.shutdown()


def test_voice_controller_availability_and_safe_stop():
    voice = VoiceController()
    expected = __import__("sys").platform == "win32"
    assert voice.stt_available() is expected
    assert voice.tts_available() is expected


def test_voice_speak_chunk_starts_before_a_full_sentence(monkeypatch):
    voice = VoiceController()
    spoken = []
    monkeypatch.setattr(voice, "speak", spoken.append)

    voice.speak_chunk("These words arrive while the model")
    assert spoken == ["These words arrive while the"]

    voice.speak_chunk(" is still writing the answer and will")
    assert len(spoken) >= 1
    assert spoken[0].startswith("These words")

    voice.speak_chunk(" continue.")
    assert any("continue" in phrase for phrase in spoken)
    assert voice.is_listening() is False
    voice.stop_listening()
    voice.stop_speaking()
    voice.speak("")


def test_voice_listening_streams_each_recognized_phrase(monkeypatch):
    import assistant.voice as voice_module

    class FakeProcess:
        def __init__(self):
            self.stdout = io.StringIO("remember to buy milk\ncall the office\n")
            self.stderr = io.StringIO("")

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(voice_module, "_ps_command", lambda _script: ["powershell"])
    monkeypatch.setattr(voice_module.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())

    voice = VoiceController()
    texts = []
    errors = []
    voice._listen(texts.append, errors.append)

    assert texts == ["remember to buy milk", "call the office"]
    assert errors == []


def test_voice_text_cleanup_removes_repeated_ngrams():
    from assistant.voice import _clean_voice_text

    assert _clean_voice_text("hello hello") == "hello"
    assert _clean_voice_text("can you help me can you help me") == "can you help me"
