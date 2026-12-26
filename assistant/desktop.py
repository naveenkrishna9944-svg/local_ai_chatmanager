"""Native Windows desktop application for Gemma Notes Assistant (Tkinter, no browser).

    python -m assistant.desktop
    python -m assistant.desktop --model gemma3n:e2b --fresh
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from .engine import Assistant
from .llm import DEFAULT_MODEL, LLMError, OllamaLLM
from .mcp_client import ROOT, MCPToolbox
from .settings import CREATIVITY_PRESETS, Settings
from .ui_helpers import context_snapshot, history_messages, parse_notes_output
from .voice import VoiceController

PALETTES = {
    "light": {
        "bg": "#F6F4EF",
        "surface": "#FFFFFF",
        "muted": "#EFECE4",
        "accent_soft": "#E8F3EC",
        "border": "#DDD7CA",
        "text": "#1E2420",
        "text_muted": "#5E6660",
        "accent": "#256347",
        "accent_hover": "#1B4B35",
        "accent_text": "#FFFFFF",
        "user_bg": "#E7F0EA",
        "tool_bg": "#EEF3EF",
        "code_bg": "#F1EFE9",
        "warn_bg": "#FEF6E6",
        "warn_fg": "#8A5A12",
        "danger": "#B43E36",
        "danger_bg": "#FCECEB",
        "online": "#2EA043",
        "checking": "#D4A72C",
    },
    "dark": {
        "bg": "#131614",
        "surface": "#1B201D",
        "muted": "#242A26",
        "accent_soft": "#1D3327",
        "border": "#2E3731",
        "text": "#EAEDE9",
        "text_muted": "#9AA59D",
        "accent": "#5CB88A",
        "accent_hover": "#70CA9D",
        "accent_text": "#0F1B14",
        "user_bg": "#1F3328",
        "tool_bg": "#212A24",
        "code_bg": "#121513",
        "warn_bg": "#312512",
        "warn_fg": "#F0B85C",
        "danger": "#EB7A72",
        "danger_bg": "#361D1B",
        "online": "#3FB950",
        "checking": "#E3B341",
    },
}


class DesktopBackend:
    """Owns the background asyncio loop, MCPToolbox, and Assistant instance."""

    def __init__(
        self,
        llm=None,
        data_dir: Path | None = None,
        model: str | None = None,
        fresh: bool = False,
    ):
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self._llm = llm or OllamaLLM(model or DEFAULT_MODEL)
        self._data_dir = Path(data_dir or ROOT / "data")
        self._fresh = fresh
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._stop_future: asyncio.Future | None = None
        self._assistant: Assistant | None = None
        self._lock: asyncio.Lock | None = None
        self._chat_task: asyncio.Task | None = None

    def start(self, timeout: float = 15.0) -> dict:
        """Start background asyncio loop + MCP server and return initial state."""
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="desktop-asyncio")
        self._thread.start()
        if not self._ready.wait(timeout):
            raise TimeoutError("Timed out starting MCP notes server.")
        if self._init_error is not None:
            raise self._init_error
        return self.get_state_sync()

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._lifespan())
        finally:
            loop.close()

    async def _lifespan(self) -> None:
        self._stop_future = asyncio.get_running_loop().create_future()
        try:
            async with MCPToolbox(env={"NOTES_DB": str(self._data_dir / "notes.db")}) as tb:
                a = Assistant(self._llm, tb, Settings(), session_path=self._data_dir / "session.json")
                if not self._fresh:
                    a.load()
                self._assistant = a
                self._lock = asyncio.Lock()
                self._ready.set()
                await self._stop_future
                a.save()
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()

    def shutdown(self) -> None:
        """Cancel active tasks, close MCPToolbox cleanly, and stop worker thread."""
        loop = self._loop
        if not loop or loop.is_closed():
            return

        def _stop():
            if self._chat_task and not self._chat_task.done():
                self._chat_task.cancel()
            if self._stop_future and not self._stop_future.done():
                self._stop_future.set_result(None)

        loop.call_soon_threadsafe(_stop)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _submit(self, coro):
        assert self._loop is not None, "backend not started"
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def get_state_sync(self) -> dict:
        return self._submit(self._get_state()).result(timeout=5.0)

    async def _get_state(self) -> dict:
        a = self._assistant
        assert a is not None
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
            "context": context_snapshot(a),
            "messages": history_messages(a),
        }

    def check_ollama(self) -> None:
        self._submit(self._check_ollama())

    def start_ollama(self) -> None:
        self._submit(self._start_ollama())

    async def _start_ollama(self) -> None:
        exe = shutil.which("ollama")
        if exe:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                subprocess.Popen([exe, "serve"], creationflags=flags)
            except OSError:
                pass
            for _ in range(20):
                await asyncio.sleep(0.5)
                if isinstance(self._assistant.llm, OllamaLLM):
                    try:
                        await self._assistant.llm.installed_models()
                        break
                    except LLMError:
                        continue
        await self._check_ollama()

    async def _check_ollama(self) -> None:
        a = self._assistant
        assert a is not None
        if not isinstance(a.llm, OllamaLLM):
            self.events.put(("ollama_status", {"reachable": True, "model_installed": True, "model": a.llm.model}))
            return
        try:
            names = await a.llm.installed_models()
        except LLMError as e:
            self.events.put(("ollama_status", {"reachable": False, "model_installed": False, "model": a.llm.model, "error": str(e)}))
            return
        wanted = a.llm.model if ":" in a.llm.model else a.llm.model + ":latest"
        self.events.put(("ollama_status", {"reachable": True, "model_installed": wanted in names, "model": a.llm.model}))

    def fetch_notes(self, query: str = "") -> None:
        self._submit(self._fetch_notes(query))

    async def _fetch_notes(self, query: str) -> None:
        a = self._assistant
        if not (a and a.toolbox):
            self.events.put(("notes_loaded", {"notes": [], "query": query}))
            return
        q = query.strip()
        try:
            raw = await a.toolbox.call("search_notes", {"keyword": q}) if q else await a.toolbox.call("list_notes", {"limit": 100})
            self.events.put(("notes_loaded", {"notes": parse_notes_output(raw), "query": q}))
        except Exception as e:
            self.events.put(("notes_error", str(e)))

    def add_note(self, text: str, tags: str = "") -> None:
        self._submit(self._add_note(text, tags))

    async def _add_note(self, text: str, tags: str) -> None:
        a = self._assistant
        if not (a and a.toolbox):
            self.events.put(("note_add_error", "MCP notes server unavailable."))
            return
        try:
            res = await a.toolbox.call("save_note", {"text": text, "tags": tags})
        except Exception as e:
            self.events.put(("note_add_error", str(e)))
            return
        if res.startswith("ERROR:"):
            self.events.put(("note_add_error", res))
        else:
            self.events.put(("note_added", res))

    def update_settings(self, *, preset: str | None = None, temperature: float | None = None, memory: str | None = None) -> None:
        self._submit(self._update_settings(preset=preset, temperature=temperature, memory=memory))

    async def _update_settings(self, *, preset: str | None = None, temperature: float | None = None, memory: str | None = None) -> None:
        a = self._assistant
        assert a is not None
        if preset:
            a.settings.apply_preset(preset)
        if temperature is not None:
            a.settings.set_temperature(temperature)
        if memory:
            a.settings.set_memory(memory)
        a.save()
        self.events.put(("settings_updated", {"settings": a.settings.to_dict(), "context": context_snapshot(a)}))

    def reset_chat(self) -> None:
        self._submit(self._reset_chat())

    async def _reset_chat(self) -> None:
        a = self._assistant
        assert a is not None and self._lock is not None
        async with self._lock:
            a.reset()
        self.events.put(("chat_reset", {"context": context_snapshot(a)}))

    def send_message(self, text: str) -> None:
        self._submit(self._send_message(text))

    def cancel_message(self) -> None:
        loop = self._loop
        if not loop or loop.is_closed():
            return

        def _cancel():
            if self._chat_task and not self._chat_task.done():
                self._chat_task.cancel()

        loop.call_soon_threadsafe(_cancel)

    async def _send_message(self, text: str) -> None:
        a = self._assistant
        assert a is not None and self._lock is not None
        used_tools = False

        def on_token(piece: str) -> None:
            self.events.put(("chat_token", piece))

        def on_event(kind: str, data) -> None:
            nonlocal used_tools
            if kind == "tool_call":
                used_tools = True
                self.events.put(("chat_tool_call", {"name": data.name, "arguments": data.arguments}))
            elif kind == "tool_result":
                call, result = data
                self.events.put(("chat_tool_result", {"name": call.name, "result": result}))
            elif kind == "tool_error":
                self.events.put(("chat_notice", f"Retrying tool call ({data})"))
            elif kind == "compact":
                parts = []
                if data.get("stubbed"):
                    parts.append(f"shortened {data['stubbed']} old tool output(s)")
                if data.get("dropped"):
                    verb = "summarised" if data.get("summarised") else "dropped"
                    parts.append(f"{verb} {data['dropped']} old exchange(s)")
                self.events.put(("chat_notice", f"Memory compacted: {', '.join(parts) or 'trimmed'}"))
            elif kind == "truncated":
                self.events.put(("chat_notice", "Your message was trimmed to fit the memory window."))

        async with self._lock:
            self._chat_task = asyncio.current_task()
            try:
                reply = await a.respond(text, on_token=on_token, on_event=on_event)
                self.events.put(("chat_done", {
                    "reply": reply.text,
                    "stats": reply.stats,
                    "context": context_snapshot(a),
                    "used_tools": used_tools,
                }))
            except asyncio.CancelledError:
                self.events.put(("chat_cancelled", {"context": context_snapshot(a)}))
            except LLMError as e:
                self.events.put(("chat_error", str(e)))
            except Exception as e:
                self.events.put(("chat_error", f"Unexpected error: {e}"))
            finally:
                self._chat_task = None


class GemmaDesktopApp:
    """Tkinter desktop window for Gemma Notes Assistant."""

    def __init__(self, root: tk.Tk, backend: DesktopBackend, initial_state: dict):
        self.root = root
        self.backend = backend
        self.theme = "light"
        self.state = initial_state
        self.streaming = False
        self._streamed_any_token = False
        self._voice_streamed = False
        self._has_messages = False
        self._search_after_id: str | None = None
        self._settings_win: tk.Toplevel | None = None
        self._settings_widgets: dict = {}
        self._talk_visible = False
        self._talk_busy = False
        self._talk_detailed = False
        self._talk_reply_text = ""
        self._talk_voice_streamed = False
        self._talk_speech_after_id: str | None = None
        self.voice = VoiceController()
        self.voice_enabled = True

        self.root.title("Gemma Notes Assistant")
        self.root.geometry("1180x780")
        self.root.minsize(820, 560)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._app_icon = _create_app_icon(self.root)
        if self._app_icon is not None:
            self.root.iconphoto(True, self._app_icon)

        self.style = ttk.Style(self.root)
        self.style.theme_use("clam")

        self._build_ui()
        self._apply_theme()
        self._populate_initial_state()

        self.backend.check_ollama()
        self.backend.fetch_notes("")
        self.root.after(25, self._poll_events)

    # --- UI Construction ----------------------------------------------------
    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        # Header
        self.header = tk.Frame(self.root, padx=14, pady=9)
        self.header.grid(row=0, column=0, sticky="ew")
        self.header.columnconfigure(1, weight=1)

        self.brand_badge = tk.Label(self.header, text="G", width=3, font=("Segoe UI", 11, "bold"), pady=4)
        self.brand_badge.grid(row=0, column=0, rowspan=2, padx=(0, 10))

        self.title_lbl = tk.Label(self.header, text="Gemma Notes", font=("Segoe UI", 12, "bold"), anchor="w")
        self.title_lbl.grid(row=0, column=1, sticky="w")

        status_row = tk.Frame(self.header)
        status_row.grid(row=1, column=1, sticky="w")
        self.status_row = status_row
        self.status_dot = tk.Label(status_row, text="\u25CF", font=("Segoe UI", 9))
        self.status_dot.pack(side="left", padx=(0, 5))
        self.model_lbl = tk.Label(status_row, text="Local assistant", font=("Segoe UI", 9))
        self.model_lbl.pack(side="left")

        btn_bar = tk.Frame(self.header)
        btn_bar.grid(row=0, column=2, rowspan=2, sticky="e")
        self.btn_bar = btn_bar

        self.voice_btn = ttk.Button(btn_bar, text="Voice on", command=self._toggle_voice)
        self.voice_btn.pack(side="left", padx=4)
        self.talk_btn = ttk.Button(btn_bar, text="Talk", command=self._toggle_talk)
        self.talk_btn.pack(side="left", padx=4)
        self.ctx_btn = ttk.Button(btn_bar, text="Memory: 0 / 4096", command=self._open_settings)
        self.ctx_btn.pack(side="left", padx=4)
        self.settings_btn = ttk.Button(btn_bar, text="Settings", command=self._open_settings)
        self.settings_btn.pack(side="left", padx=4)
        self.theme_btn = ttk.Button(btn_bar, text="Dark", command=self._toggle_theme)
        self.theme_btn.pack(side="left", padx=4)
        self.reset_btn = ttk.Button(btn_bar, text="New chat", command=self._on_reset)
        self.reset_btn.pack(side="left", padx=(4, 0))

        # Offline / Missing model banner (row 1, hidden initially)
        self.banner = tk.Frame(self.root, padx=14, pady=7)
        self.banner_lbl = tk.Label(self.banner, text="", font=("Segoe UI", 9), anchor="w", justify="left")
        self.banner_lbl.pack(side="left", fill="x", expand=True)
        self.recheck_btn = ttk.Button(self.banner, text="Recheck", command=self.backend.check_ollama)
        self.recheck_btn.pack(side="right")
        self.start_ollama_btn = ttk.Button(self.banner, text="Start Ollama", style="Accent.TButton", command=self._on_start_ollama)
        self.start_ollama_btn.pack(side="right", padx=(0, 6))

        # Main split workspace
        self.paned = tk.PanedWindow(self.root, orient="horizontal", sashwidth=5, bd=0)
        self.paned.grid(row=2, column=0, sticky="nsew")

        # Left Chat Pane
        self.chat_pane = tk.Frame(self.paned)
        self.chat_pane.rowconfigure(0, weight=1)
        self.chat_pane.columnconfigure(0, weight=1)
        self.paned.add(self.chat_pane, stretch="always", minsize=460)

        # Chat body stack (empty welcome frame + scrollable text log)
        self.chat_body_wrap = tk.Frame(self.chat_pane)
        self.chat_body_wrap.grid(row=0, column=0, sticky="nsew")
        self.chat_body_wrap.rowconfigure(0, weight=1)
        self.chat_body_wrap.columnconfigure(0, weight=1)

        self.chat_text = tk.Text(
            self.chat_body_wrap,
            wrap="word",
            padx=20,
            pady=16,
            bd=0,
            highlightthickness=0,
            font=("Segoe UI", 10),
            state="disabled",
            cursor="arrow",
        )
        self.chat_scroll = ttk.Scrollbar(self.chat_body_wrap, orient="vertical", command=self.chat_text.yview)
        self.chat_text.configure(yscrollcommand=self.chat_scroll.set)
        self.chat_text.bind("<Button-1>", lambda _e: self.chat_text.focus_set())
        self.chat_text.grid(row=0, column=0, sticky="nsew")
        self.chat_scroll.grid(row=0, column=1, sticky="ns")

        # Welcome overlay inside chat area when empty
        self.welcome_frame = tk.Frame(self.chat_body_wrap, padx=28, pady=28)
        self.welcome_badge = tk.Label(
            self.welcome_frame,
            text="100% Local  \u2022  Ollama + MCP",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
        )
        self.welcome_badge.pack(pady=(16, 10))
        self.welcome_title = tk.Label(
            self.welcome_frame,
            text="Hi! What would you like to remember or look up?",
            font=("Segoe UI", 15, "bold"),
            wraplength=520,
            justify="center",
        )
        self.welcome_title.pack(pady=(0, 8))
        self.welcome_sub = tk.Label(
            self.welcome_frame,
            text="Everything runs privately on your laptop. Ask me to save notes, search them, or just chat.",
            font=("Segoe UI", 10),
            wraplength=500,
            justify="center",
        )
        self.welcome_sub.pack(pady=(0, 18))

        starters_grid = tk.Frame(self.welcome_frame)
        starters_grid.pack()
        self.starters_grid = starters_grid
        starters = [
            ("Save a note", "Remember that my dentist appointment is next Tuesday at 10am"),
            ("Show all notes", "Show all my notes"),
            ("Search notes", "What notes do I have about passwords or codes?"),
            ("How memory works", "Summarize what we talked about so far"),
        ]
        self.starter_buttons: list[tk.Button] = []
        for idx, (title, prompt) in enumerate(starters):
            btn = tk.Button(
                starters_grid,
                text=f"{title}\n\"{prompt}\"",
                font=("Segoe UI", 9),
                justify="left",
                anchor="w",
                width=34,
                padx=12,
                pady=10,
                bd=1,
                relief="solid",
                cursor="hand2",
                command=lambda p=prompt: self._submit_text(p),
            )
            btn.grid(row=idx // 2, column=idx % 2, padx=6, pady=6, sticky="nsew")
            self.starter_buttons.append(btn)

        # Composer area
        self.composer_outer = tk.Frame(self.chat_pane, padx=16, pady=12)
        self.composer_outer.grid(row=1, column=0, sticky="ew")
        self.composer_outer.columnconfigure(0, weight=1)

        self.composer_box = tk.Frame(self.composer_outer, padx=10, pady=8, bd=1, relief="solid")
        self.composer_box.grid(row=0, column=0, sticky="ew")
        self.composer_box.columnconfigure(0, weight=1)

        self.input_text = tk.Text(
            self.composer_box,
            height=3,
            wrap="word",
            bd=0,
            highlightthickness=0,
            font=("Segoe UI", 10),
        )
        self.input_text.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.input_text.bind("<Return>", self._on_enter)
        self.input_text.bind("<Shift-Return>", lambda _e: None)

        self.send_btn = ttk.Button(self.composer_box, text="Send", style="Accent.TButton", command=self._on_send_click)
        self.send_btn.grid(row=0, column=2, sticky="se")
        self.stop_btn = ttk.Button(self.composer_box, text="Stop", command=self._on_stop_click)
        self.mic_btn = ttk.Button(self.composer_box, text="Mic", command=self._toggle_voice_input)
        self.mic_btn.grid(row=0, column=1, sticky="se", padx=(0, 6))

        self.hint_lbl = tk.Label(
            self.composer_outer,
            text="Enter to send  \u2022  Shift+Enter for new line  \u2022  Notes stored locally in SQLite",
            font=("Segoe UI", 8),
        )
        self.hint_lbl.grid(row=1, column=0, pady=(5, 0))

        # Right Notes Sidebar
        self.notes_pane = tk.Frame(self.paned, width=330)
        self.notes_pane.rowconfigure(3, weight=1)
        self.notes_pane.columnconfigure(0, weight=1)
        self.paned.add(self.notes_pane, minsize=270)

        self.notes_head = tk.Frame(self.notes_pane, padx=12, pady=10)
        self.notes_head.grid(row=0, column=0, sticky="ew")
        self.notes_title = tk.Label(self.notes_head, text="Saved Notes (0)", font=("Segoe UI", 10, "bold"))
        self.notes_title.pack(side="left")
        self.refresh_notes_btn = ttk.Button(self.notes_head, text="Refresh", command=self._refresh_notes)
        self.refresh_notes_btn.pack(side="right", padx=(4, 0))
        self.toggle_add_btn = ttk.Button(self.notes_head, text="+ Add", style="Accent.TButton", command=self._toggle_add_note)
        self.toggle_add_btn.pack(side="right")

        # Collapsible Quick-Add Note form
        self.add_note_frame = tk.Frame(self.notes_pane, padx=12, pady=8)
        self.add_note_text = tk.Text(self.add_note_frame, height=3, wrap="word", font=("Segoe UI", 9), bd=1, relief="solid")
        self.add_note_text.pack(fill="x", pady=(0, 6))
        add_row = tk.Frame(self.add_note_frame)
        add_row.pack(fill="x")
        self.add_row = add_row
        self.add_tags_entry = ttk.Entry(add_row)
        self.add_tags_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.add_tags_entry.insert(0, "")
        self.save_note_btn = ttk.Button(add_row, text="Save", style="Accent.TButton", command=self._on_save_note)
        self.save_note_btn.pack(side="right")
        self.add_tags_hint = tk.Label(self.add_note_frame, text="Optional tags above (e.g. work, wifi)", font=("Segoe UI", 8), anchor="w")
        self.add_tags_hint.pack(fill="x", pady=(3, 0))

        # Search input
        self.search_wrap = tk.Frame(self.notes_pane, padx=12, pady=8)
        self.search_wrap.grid(row=2, column=0, sticky="ew")
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", self._on_search_change)
        self.search_entry = ttk.Entry(self.search_wrap, textvariable=self.search_var)
        self.search_entry.pack(side="left", fill="x", expand=True)
        self.clear_search_btn = ttk.Button(self.search_wrap, text="Clear", width=5, command=lambda: self.search_var.set(""))
        self.clear_search_btn.pack(side="right", padx=(6, 0))

        # Scrollable Notes Canvas
        notes_scroll_wrap = tk.Frame(self.notes_pane)
        notes_scroll_wrap.grid(row=3, column=0, sticky="nsew")
        notes_scroll_wrap.rowconfigure(0, weight=1)
        notes_scroll_wrap.columnconfigure(0, weight=1)
        self.notes_scroll_wrap = notes_scroll_wrap

        self.notes_canvas = tk.Canvas(notes_scroll_wrap, bd=0, highlightthickness=0)
        self.notes_scrollbar = ttk.Scrollbar(notes_scroll_wrap, orient="vertical", command=self.notes_canvas.yview)
        self.notes_inner = tk.Frame(self.notes_canvas, padx=12, pady=8)
        self.notes_window_id = self.notes_canvas.create_window((0, 0), window=self.notes_inner, anchor="nw")
        self.notes_canvas.configure(yscrollcommand=self.notes_scrollbar.set)
        self.notes_canvas.grid(row=0, column=0, sticky="nsew")
        self.notes_scrollbar.grid(row=0, column=1, sticky="ns")

        self.notes_inner.bind("<Configure>", lambda _e: self.notes_canvas.configure(scrollregion=self.notes_canvas.bbox("all")))
        self.notes_canvas.bind("<Configure>", lambda e: self.notes_canvas.itemconfigure(self.notes_window_id, width=e.width))
        self.notes_canvas.bind("<MouseWheel>", self._on_notes_wheel)

        # Full-screen Talk view: a separate root-level surface that leaves Chat and Notes unchanged.
        self.talk_pane = tk.Frame(self.root)
        self.talk_pane.rowconfigure(4, weight=1)
        self.talk_pane.columnconfigure(0, weight=1)

        talk_head = tk.Frame(self.talk_pane, padx=12, pady=10)
        talk_head.grid(row=0, column=0, sticky="ew")
        self.talk_head = talk_head
        self.talk_title = tk.Label(talk_head, text="AI Talk", font=("Segoe UI", 11, "bold"))
        self.talk_title.pack(side="left")
        self.close_talk_btn = ttk.Button(talk_head, text="Close", command=self._toggle_talk)
        self.close_talk_btn.pack(side="right")

        talk_mode = tk.Frame(self.talk_pane, padx=12, pady=6)
        talk_mode.grid(row=1, column=0, sticky="ew")
        self.talk_mode = talk_mode
        self.talk_concise_btn = ttk.Button(talk_mode, text="Concise", command=lambda: self._set_talk_mode(False))
        self.talk_concise_btn.pack(side="left", fill="x", expand=True)
        self.talk_detailed_btn = ttk.Button(talk_mode, text="Detailed", command=lambda: self._set_talk_mode(True))
        self.talk_detailed_btn.pack(side="left", fill="x", expand=True, padx=(6, 0))

        talk_orb_frame = tk.Frame(self.talk_pane)
        talk_orb_frame.grid(row=2, column=0, pady=(18, 4))
        self.talk_orb_frame = talk_orb_frame
        self.talk_orb = tk.Label(
            talk_orb_frame,
            text="\u25cf",
            font=("Segoe UI", 48),
            width=4,
            height=2,
            anchor="center",
        )
        self.talk_orb.pack()
        self.talk_mic_btn = tk.Canvas(
            talk_orb_frame,
            width=68,
            height=68,
            bd=0,
            highlightthickness=0,
            cursor="hand2",
        )
        self.talk_mic_circle = self.talk_mic_btn.create_oval(
            4, 4, 64, 64, fill="#256347", outline=""
        )
        self.talk_mic_text = self.talk_mic_btn.create_text(
            34, 34, text="\u25cf", font=("Segoe UI", 15, "bold"),
            fill="#ffffff",
        )
        self.talk_mic_btn.bind("<Button-1>", lambda _event: None if self.talk_mic_disabled else self._toggle_talk_mic())
        self.talk_mic_disabled = False
        self.talk_mic_btn.place(relx=0.5, rely=0.5, anchor="center")
        self.talk_status = tk.Label(
            self.talk_pane,
            text="Ready",
            font=("Segoe UI", 10, "bold"),
            wraplength=300,
        )
        self.talk_status.grid(row=3, column=0, pady=(0, 8), sticky="n")

        talk_text_wrap = tk.Frame(self.talk_pane)
        talk_text_wrap.grid(row=4, column=0, sticky="nsew", padx=12)
        talk_text_wrap.rowconfigure(0, weight=1)
        talk_text_wrap.columnconfigure(0, weight=1)
        self.talk_text = tk.Text(
            talk_text_wrap,
            wrap="word",
            bd=0,
            highlightthickness=0,
            font=("Segoe UI", 9),
            state="disabled",
        )
        talk_scroll = ttk.Scrollbar(talk_text_wrap, orient="vertical", command=self.talk_text.yview)
        self.talk_text.configure(yscrollcommand=talk_scroll.set)
        self.talk_text.grid(row=0, column=0, sticky="nsew")
        talk_scroll.grid(row=0, column=1, sticky="ns")

        talk_composer = tk.Frame(self.talk_pane, padx=12, pady=10)
        talk_composer.grid(row=5, column=0, sticky="ew")
        talk_composer.columnconfigure(0, weight=1)
        self.talk_input = tk.Text(talk_composer, height=2, wrap="word", font=("Segoe UI", 9), bd=1, relief="solid")
        self.talk_input.grid(row=0, column=0, sticky="ew")
        self.talk_input.bind("<Return>", self._on_talk_enter)
        self.talk_input.bind("<Shift-Return>", lambda _e: None)
        self.talk_send_btn = ttk.Button(talk_composer, text="Send", style="Accent.TButton", command=self._on_talk_send)
        self.talk_send_btn.grid(row=1, column=0, sticky="e", pady=(6, 0))

        self.talk_pane.grid_remove()

    # --- Theme --------------------------------------------------------------
    def _toggle_theme(self) -> None:
        self.theme = "dark" if self.theme == "light" else "light"
        self.theme_btn.configure(text="Light" if self.theme == "dark" else "Dark")
        self._apply_theme()
        self._render_notes(getattr(self, "_last_notes", []), getattr(self, "_last_query", ""))

    def _apply_theme(self) -> None:
        p = PALETTES[self.theme]
        self.root.configure(bg=p["bg"])

        self.style.configure("TButton", padding=(10, 5), font=("Segoe UI", 9), background=p["muted"], foreground=p["text"], bordercolor=p["border"])
        self.style.map("TButton", background=[("active", p["border"])])
        self.style.configure("Accent.TButton", padding=(11, 5), font=("Segoe UI", 9, "bold"), background=p["accent"], foreground=p["accent_text"], bordercolor=p["accent"])
        self.style.map("Accent.TButton", background=[("active", p["accent_hover"])])
        self.style.configure("TEntry", fieldbackground=p["surface"], foreground=p["text"], bordercolor=p["border"], padding=5)
        self.style.configure("TScale", background=p["surface"], troughcolor=p["muted"])
        self.style.configure("Horizontal.TProgressbar", troughcolor=p["muted"], background=p["accent"])

        for w in (
            self.header, self.status_row, self.btn_bar, self.notes_head, self.search_wrap,
            self.notes_pane, self.notes_scroll_wrap, self.notes_inner, self.add_row,
            self.talk_pane, self.talk_head, self.talk_mode,
        ):
            w.configure(bg=p["surface"])
        self.notes_canvas.configure(bg=p["surface"])
        self.add_note_frame.configure(bg=p["muted"])
        self.add_note_text.configure(bg=p["surface"], fg=p["text"], insertbackground=p["text"], highlightbackground=p["border"])
        self.add_tags_hint.configure(bg=p["muted"], fg=p["text_muted"])

        self.brand_badge.configure(bg=p["accent"], fg=p["accent_text"])
        self.title_lbl.configure(bg=p["surface"], fg=p["text"])
        self.model_lbl.configure(bg=p["surface"], fg=p["text_muted"])
        self.status_dot.configure(bg=p["surface"])
        self.notes_title.configure(bg=p["surface"], fg=p["text"])

        self.banner.configure(bg=p["warn_bg"])
        self.banner_lbl.configure(bg=p["warn_bg"], fg=p["warn_fg"])

        self.paned.configure(bg=p["border"])
        self.chat_pane.configure(bg=p["bg"])
        self.chat_body_wrap.configure(bg=p["bg"])
        self.chat_text.configure(bg=p["bg"], fg=p["text"], selectbackground=p["accent_soft"])

        self.welcome_frame.configure(bg=p["bg"])
        self.starters_grid.configure(bg=p["bg"])
        self.welcome_badge.configure(bg=p["accent_soft"], fg=p["accent"])
        self.welcome_title.configure(bg=p["bg"], fg=p["text"])
        self.welcome_sub.configure(bg=p["bg"], fg=p["text_muted"])
        for btn in self.starter_buttons:
            btn.configure(bg=p["surface"], fg=p["text"], activebackground=p["accent_soft"], activeforeground=p["text"], highlightbackground=p["border"])

        self.composer_outer.configure(bg=p["bg"])
        self.composer_box.configure(bg=p["surface"], highlightbackground=p["border"])
        self.input_text.configure(bg=p["surface"], fg=p["text"], insertbackground=p["text"])
        self.hint_lbl.configure(bg=p["bg"], fg=p["text_muted"])
        self.talk_title.configure(bg=p["surface"], fg=p["text"])
        self.talk_status.configure(bg=p["surface"], fg=p["text_muted"])
        self.talk_orb.configure(bg=p["surface"], fg=p["accent"])
        self.talk_orb_frame.configure(bg=p["surface"])
        self.talk_mic_btn.configure(bg=p["surface"])
        self.talk_mic_btn.itemconfigure(
            self.talk_mic_circle,
            fill=p["muted"] if getattr(self, "talk_mic_disabled", False) else p["accent"],
        )
        self.talk_mic_btn.itemconfigure(self.talk_mic_text, fill=p["accent_text"])
        self.talk_text.configure(bg=p["surface"], fg=p["text"])
        self.talk_input.configure(bg=p["surface"], fg=p["text"], insertbackground=p["text"], highlightbackground=p["border"])

        # Text widget tags
        self.chat_text.tag_configure("user_label", foreground=p["accent"], font=("Segoe UI", 9, "bold"), spacing1=10)
        self.chat_text.tag_configure("user_body", background=p["user_bg"], foreground=p["text"], font=("Segoe UI", 10), lmargin1=12, lmargin2=12, rmargin=12, spacing1=4, spacing3=8)
        self.chat_text.tag_configure("assistant_label", foreground=p["text_muted"], font=("Segoe UI", 9, "bold"), spacing1=10)
        self.chat_text.tag_configure("assistant_body", foreground=p["text"], font=("Segoe UI", 10), lmargin1=6, lmargin2=6, spacing1=2, spacing3=4)
        self.chat_text.tag_configure("bold", font=("Segoe UI", 10, "bold"))
        self.chat_text.tag_configure("italic", font=("Segoe UI", 10, "italic"))
        self.chat_text.tag_configure("inline_code", background=p["code_bg"], font=("Consolas", 9))
        self.chat_text.tag_configure("tool_line", background=p["tool_bg"], foreground=p["accent"], font=("Consolas", 9), lmargin1=10, lmargin2=10, spacing1=2, spacing3=2)
        self.chat_text.tag_configure("notice", background=p["accent_soft"], foreground=p["accent"], font=("Segoe UI", 9), lmargin1=10, lmargin2=10, spacing1=3, spacing3=3)
        self.chat_text.tag_configure("error_msg", background=p["danger_bg"], foreground=p["danger"], font=("Segoe UI", 9, "bold"), lmargin1=10, lmargin2=10, spacing1=4, spacing3=4)
        self.chat_text.tag_configure("meta_footer", foreground=p["text_muted"], font=("Segoe UI", 8), lmargin1=6, spacing3=8)
        self.talk_text.tag_configure("talk_label", foreground=p["accent"], font=("Segoe UI", 9, "bold"), spacing1=8)
        self.talk_text.tag_configure("talk_user", background=p["user_bg"], foreground=p["text"], lmargin1=8, lmargin2=8, rmargin=8)
        self.talk_text.tag_configure("talk_body", foreground=p["text"], lmargin1=6, lmargin2=6, spacing1=2, spacing3=4)

    # --- Initial State ------------------------------------------------------
    def _populate_initial_state(self) -> None:
        model = self.state.get("model") or "gemma3n:e2b"
        self.model_lbl.configure(text=f"Model: {model}")
        self._update_context_ui(self.state.get("context", {}))
        self._update_hint_line()
        if not self.voice.stt_available():
            self.mic_btn.configure(state="disabled")
            self.mic_btn.configure(text="Mic unavailable")
            self._set_talk_mic_disabled(True)
            self._set_talk_mic_text("\u25cf")
        if not self.voice.tts_available():
            self.voice_enabled = False
            self.voice_btn.configure(text="Voice unavailable", state="disabled")

        msgs = self.state.get("messages") or []
        if msgs:
            self._show_welcome(False)
            for m in msgs:
                if m["role"] == "user":
                    self._append_user(m["text"])
                else:
                    self._append_assistant_header()
                    for tc in m.get("tool_calls", []):
                        self._append_tool_line(f"[tool] {tc['name']}({json.dumps(tc.get('arguments', {}), ensure_ascii=False)})")
                        first = (tc.get("result") or "").splitlines()[0] if tc.get("result") else ""
                        if first:
                            self._append_tool_line(f"  [result] {first[:140]}")
                    self._append_assistant_chunk(m["text"])
                    self._append_chat_text("\n", "assistant_body")
        else:
            self._show_welcome(True)

    def _show_welcome(self, visible: bool) -> None:
        self._has_messages = not visible
        if visible:
            self.welcome_frame.place(relx=0.5, rely=0.45, anchor="center")
        else:
            self.welcome_frame.place_forget()

    def _update_context_ui(self, ctx: dict) -> None:
        if not ctx:
            return
        self.state["context"] = ctx
        used = ctx.get("used", 0)
        num_ctx = ctx.get("num_ctx", 4096)
        self.ctx_btn.configure(text=f"Memory: {used} / {num_ctx}")
        if self._settings_win and self._settings_win.winfo_exists():
            budget = ctx.get("budget", 3584)
            self._settings_widgets["ctx_lbl"].configure(text=f"{used} / {budget} tokens")
            self._settings_widgets["ctx_bar"]["value"] = min(100, (used / max(1, budget)) * 100)
            self._settings_widgets["exchanges_lbl"].configure(text=f"{ctx.get('exchanges', 0)} exchange(s) in active window")
            box = self._settings_widgets["summary_text"]
            box.configure(state="normal")
            box.delete("1.0", "end")
            box.insert("1.0", ctx.get("summary") or "No summary yet \u2014 older messages haven't been compacted.")
            box.configure(state="disabled")

    def _update_hint_line(self) -> None:
        s = self.state.get("settings", {})
        temp = s.get("temperature", 0.7)
        self.hint_lbl.configure(
            text=f"Temp {temp:.1f}  \u2022  Enter to send  \u2022  Shift+Enter for new line  \u2022  Notes stored locally in SQLite"
        )

    # --- Chat Rendering -----------------------------------------------------
    def _append_chat_text(self, text: str, *tags: str) -> None:
        self.chat_text.configure(state="normal")
        self.chat_text.insert("end", text, tags)
        self.chat_text.see("end")
        self.chat_text.configure(state="disabled")

    def _append_user(self, text: str) -> None:
        self._show_welcome(False)
        self._append_chat_text("You\n", "user_label")
        self._append_chat_text(f"{text}\n", "user_body")

    def _append_assistant_header(self) -> None:
        self._show_welcome(False)
        model = self.state.get("model") or "Gemma"
        self._append_chat_text(f"Gemma ({model})\n", "assistant_label")

    def _append_tool_line(self, line: str) -> None:
        self._append_chat_text(f"{line}\n", "tool_line")

    def _append_assistant_chunk(self, text: str) -> None:
        self._append_chat_text(text, "assistant_body")

    # --- Chat Actions -------------------------------------------------------
    def _on_enter(self, event) -> str | None:
        if event.state & 0x1:  # Shift held
            return None
        self._on_send_click()
        return "break"

    def _on_send_click(self) -> None:
        text = self.input_text.get("1.0", "end").strip()
        if not text or self.streaming:
            return
        self.input_text.delete("1.0", "end")
        self._submit_text(text)

    def _submit_text(self, text: str) -> None:
        text = text.strip()
        if not text or self.streaming:
            return
        self.voice.stop_speaking()
        self._voice_streamed = False
        self._set_streaming(True)
        self._streamed_any_token = False
        self._append_user(text)
        self._append_assistant_header()
        self.backend.send_message(text)

    def _on_stop_click(self) -> None:
        if self.streaming:
            self.voice.stop_speaking()
            self.backend.cancel_message()

    def _toggle_talk(self) -> None:
        if self._talk_visible:
            if self.voice.is_listening():
                self.voice.stop_listening()
            self.voice.stop_speaking()
            if getattr(self, "_talk_speech_after_id", None) is not None:
                self.root.after_cancel(self._talk_speech_after_id)
                self._talk_speech_after_id = None
            self.talk_pane.grid_remove()
            self.paned.grid(row=2, column=0, sticky="nsew")
            self.banner.grid_forget()
            if getattr(self, "_ollama_banner_visible", False):
                self.banner.grid(row=1, column=0, sticky="ew")
            self._talk_visible = False
            self.talk_btn.configure(text="Talk")
            self._set_talk_mic_text("\u25cf")
            self.title_lbl.configure(text="Gemma Notes")
            self.voice_btn.pack(side="left", padx=4)
            self.ctx_btn.pack(side="left", padx=4)
            self.settings_btn.pack(side="left", padx=4)
            self.theme_btn.pack(side="left", padx=4)
            self.reset_btn.pack(side="left", padx=(4, 0))
            return
        self.paned.grid_remove()
        self.talk_pane.grid(row=2, column=0, sticky="nsew")
        self.talk_pane.configure(width=1180)
        self.banner.grid_forget()
        self.talk_status.configure(text="Ready")
        self.talk_orb.configure(text="\u25cf")
        self._talk_visible = True
        self.talk_btn.configure(text="Close Talk")
        self.title_lbl.configure(text="AI Talk")
        self.voice_btn.pack_forget()
        self.ctx_btn.pack_forget()
        self.settings_btn.pack_forget()
        self.theme_btn.pack_forget()
        self.reset_btn.pack_forget()
        self.talk_input.focus_set()

    def _set_talk_mic_text(self, text: str) -> None:
        self.talk_mic_btn.itemconfigure(self.talk_mic_text, text=text)

    def _set_talk_mic_disabled(self, disabled: bool) -> None:
        self.talk_mic_disabled = disabled
        p = PALETTES[self.theme]
        fill = p["muted"] if disabled else p["accent"]
        self.talk_mic_btn.itemconfigure(self.talk_mic_circle, fill=fill)
        self.talk_mic_btn.configure(cursor="arrow" if disabled else "hand2")

    def _set_talk_mode(self, detailed: bool) -> None:
        self._talk_detailed = detailed
        if detailed:
            self.talk_detailed_btn.configure(text="Detailed *")
            self.talk_concise_btn.configure(text="Concise")
        else:
            self.talk_concise_btn.configure(text="Concise *")
            self.talk_detailed_btn.configure(text="Detailed")

    def _append_talk_text(self, text: str, tag: str = "talk_body") -> None:
        self.talk_text.configure(state="normal")
        self.talk_text.insert("end", text, tag)
        self.talk_text.see("end")
        self.talk_text.configure(state="disabled")

    def _append_talk_message(self, role: str, text: str) -> None:
        label = "You" if role == "user" else "Gemma"
        self._append_talk_text(f"{label}\n", "talk_label")
        self._append_talk_text(f"{text}\n\n", "talk_user" if role == "user" else "talk_body")

    def _toggle_talk_mic(self) -> None:
        if getattr(self, "talk_mic_disabled", False):
            return
        if self.voice.is_listening():
            self.voice.stop_listening()
            self._set_talk_mic_text("\u25cf")
            return
        if not self.voice.stt_available():
            self.talk_status.configure(text="Voice input unavailable")
            return
        if not self.voice.start_listening(self._on_talk_voice_text, self._on_talk_voice_error):
            return
        self._set_talk_mic_text("\u25a0")
        self.talk_status.configure(text="Listening...")
        self.talk_orb.configure(text="\u25ce")

    def _on_talk_voice_text(self, text: str) -> None:
        def apply() -> None:
            if self._talk_busy:
                return
            self._set_talk_mic_text("\u25cf")
            self.voice.stop_listening()
            self._send_talk_text(text)
        self.root.after(0, apply)

    def _on_talk_voice_error(self, message: str) -> None:
        def apply() -> None:
            self._set_talk_mic_text("\u25cf")
            self.talk_status.configure(text=message)
            self.talk_orb.configure(text="\u25cf")
        self.root.after(0, apply)

    def _on_talk_enter(self, event: tk.Event) -> str:
        if not (event.state & 0x1):
            self._on_talk_send()
            return "break"
        return None

    def _on_talk_send(self) -> None:
        text = self.talk_input.get("1.0", "end").strip()
        self.talk_input.delete("1.0", "end")
        self._send_talk_text(text)

    def _send_talk_text(self, text: str) -> None:
        text = text.strip()
        if not text or self._talk_busy:
            return
        prompt = text
        if self._talk_detailed:
            prompt = f"{text}\nPlease explain in detail."
        else:
            prompt = f"{text}\nAnswer briefly and directly in 1-3 short sentences."

        self._talk_busy = True
        self._talk_reply_text = ""
        self._talk_voice_streamed = False
        self.talk_status.configure(text="Thinking...")
        self.talk_orb.configure(text="\u25cc")
        self._append_talk_message("user", text)
        self._append_talk_text("Gemma\n", "talk_label")
        self._set_streaming(True)
        self.backend.send_message(prompt)

    def _toggle_voice(self) -> None:
        if not self.voice.tts_available():
            return
        self.voice_enabled = not self.voice_enabled
        self.voice_btn.configure(text="Voice on" if self.voice_enabled else "Voice off")
        if not self.voice_enabled:
            self.voice.stop_speaking()

    def _toggle_voice_input(self) -> None:
        if self.voice.is_listening():
            self.voice.stop_listening()
            self.mic_btn.configure(text="Mic")
            return

        if not self.voice.stt_available():
            self._append_chat_text("[Voice input unavailable on this system]\n", "notice")
            return

        if not self.voice.start_listening(self._on_voice_text, self._on_voice_error):
            return
        self.mic_btn.configure(text="Listening...")

    def _on_voice_text(self, text: str) -> None:
        def apply() -> None:
            if self.voice.is_listening():
                self.mic_btn.configure(text="Listening...")
            else:
                self.mic_btn.configure(text="Mic")
            current = self.input_text.get("1.0", "end").strip()
            combined = f"{current} {text}".strip()
            self.input_text.configure(state="normal")
            self.input_text.delete("1.0", "end")
            self.input_text.insert("1.0", combined)
            self.input_text.focus_set()

        self.root.after(0, apply)

    def _on_voice_error(self, message: str) -> None:
        def apply() -> None:
            self.mic_btn.configure(text="Mic")
            self._append_chat_text(f"[{message}]\n", "notice")

        self.root.after(0, apply)

    def _set_streaming(self, active: bool) -> None:
        self.streaming = active
        if active:
            self.send_btn.grid_remove()
            self.stop_btn.grid(row=0, column=2, sticky="se")
            self.input_text.configure(state="disabled")
            self.reset_btn.configure(state="disabled")
        else:
            self.stop_btn.grid_remove()
            self.send_btn.grid(row=0, column=2, sticky="se")
            self.input_text.configure(state="normal")
            self.reset_btn.configure(state="normal")
            self.input_text.focus_set()

    def _on_reset(self) -> None:
        if self.streaming:
            return
        if self._has_messages:
            ok = messagebox.askyesno(
                "New conversation",
                "Clear this conversation?\nYour saved notes will remain safe.",
                parent=self.root,
            )
            if not ok:
                return
        self.voice.stop_speaking()
        self.voice.stop_listening()
        self.backend.reset_chat()

    # --- Notes Sidebar ------------------------------------------------------
    def _on_notes_wheel(self, event) -> None:
        self.notes_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _toggle_add_note(self) -> None:
        if self.add_note_frame.winfo_ismapped():
            self.add_note_frame.grid_forget()
        else:
            self.add_note_frame.grid(row=1, column=0, sticky="ew")
            self.add_note_text.focus_set()

    def _on_save_note(self) -> None:
        text = self.add_note_text.get("1.0", "end").strip()
        tags = self.add_tags_entry.get().strip()
        if not text:
            messagebox.showwarning("Empty note", "Please enter some note text first.", parent=self.root)
            return
        self.backend.add_note(text, tags)

    def _on_search_change(self, *_args) -> None:
        if self._search_after_id is not None:
            self.root.after_cancel(self._search_after_id)
        self._search_after_id = self.root.after(220, self._refresh_notes)

    def _refresh_notes(self) -> None:
        self._search_after_id = None
        self.backend.fetch_notes(self.search_var.get())

    def _render_notes(self, notes: list[dict], query: str) -> None:
        self._last_notes = notes
        self._last_query = query
        p = PALETTES[self.theme]
        notes = sorted(notes, key=lambda note: int(note["id"]), reverse=True)

        if not query:
            self.notes_title.configure(text=f"Saved Notes ({len(notes)})")

        for child in self.notes_inner.winfo_children():
            child.destroy()

        if not notes:
            msg = f'No notes match "{query}".' if query else 'No notes saved yet.\nTell Gemma "remember that..." or click + Add.'
            lbl = tk.Label(self.notes_inner, text=msg, bg=p["surface"], fg=p["text_muted"], font=("Segoe UI", 9), justify="center", wraplength=260, pady=24)
            lbl.pack(fill="x")
            return

        for note in notes:
            card = tk.Frame(self.notes_inner, bg=p["bg"], padx=10, pady=8, bd=1, relief="solid", highlightbackground=p["border"])
            card.pack(fill="x", pady=(0, 8))

            head = tk.Frame(card, bg=p["bg"])
            head.pack(fill="x")
            tk.Label(head, text=f"#{note['id']}", bg=p["bg"], fg=p["accent"], font=("Consolas", 9, "bold")).pack(side="left")
            tk.Label(head, text=note["created_at"], bg=p["bg"], fg=p["text_muted"], font=("Segoe UI", 8)).pack(side="right")

            body = tk.Label(card, text=note["text"], bg=p["bg"], fg=p["text"], font=("Segoe UI", 9), justify="left", anchor="w", wraplength=275)
            body.pack(fill="x", pady=(4, 0))

            if note.get("tags"):
                tk.Label(card, text=f"Tags: {note['tags']}", bg=p["accent_soft"], fg=p["accent"], font=("Segoe UI", 8), padx=6, pady=2, anchor="w").pack(anchor="w", pady=(5, 0))

            for widget in (card, head, body):
                widget.bind("<MouseWheel>", self._on_notes_wheel)

    # --- Settings & Memory Window -------------------------------------------
    def _open_settings(self) -> None:
        if self._settings_win and self._settings_win.winfo_exists():
            self._settings_win.lift()
            return
        p = PALETTES[self.theme]
        win = tk.Toplevel(self.root)
        win.title("Assistant Settings & Memory")
        win.geometry("500x580")
        win.configure(bg=p["surface"], padx=18, pady=16)
        win.transient(self.root)
        self._settings_win = win

        s = self.state.get("settings", {})
        ctx = self.state.get("context", {})

        tk.Label(win, text="Creativity Preset", bg=p["surface"], fg=p["text"], font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
        tk.Label(win, text="Lower temperature gives more reliable tool calls.", bg=p["surface"], fg=p["text_muted"], font=("Segoe UI", 8), anchor="w").pack(fill="x", pady=(0, 6))
        preset_row = tk.Frame(win, bg=p["surface"])
        preset_row.pack(fill="x", pady=(0, 12))
        for name, vals in CREATIVITY_PRESETS.items():
            ttk.Button(
                preset_row,
                text=f"{name.title()} ({vals['temperature']})",
                command=lambda n=name: self.backend.update_settings(preset=n),
            ).pack(side="left", expand=True, fill="x", padx=3)

        temp_head = tk.Frame(win, bg=p["surface"])
        temp_head.pack(fill="x")
        tk.Label(temp_head, text="Temperature", bg=p["surface"], fg=p["text"], font=("Segoe UI", 10, "bold")).pack(side="left")
        temp_lbl = tk.Label(temp_head, text=f"{s.get('temperature', 0.7):.1f}", bg=p["muted"], fg=p["text"], font=("Consolas", 9), padx=6, pady=2)
        temp_lbl.pack(side="right")

        temp_var = tk.DoubleVar(value=float(s.get("temperature", 0.7)))
        scale = ttk.Scale(win, from_=0.0, to=2.0, variable=temp_var, command=lambda v: temp_lbl.configure(text=f"{float(v):.1f}"))
        scale.pack(fill="x", pady=(4, 12))
        scale.bind("<ButtonRelease-1>", lambda _e: self.backend.update_settings(temperature=round(temp_var.get(), 1)))

        tk.Label(win, text="Memory Window (Context Size)", bg=p["surface"], fg=p["text"], font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
        tk.Label(win, text="Larger windows remember more turns, use more RAM, and reload the model.", bg=p["surface"], fg=p["text_muted"], font=("Segoe UI", 8), anchor="w").pack(fill="x", pady=(0, 6))
        mem_row = tk.Frame(win, bg=p["surface"])
        mem_row.pack(fill="x", pady=(0, 14))
        for level, tokens in (("short", 2048), ("medium", 4096), ("long", 8192)):
            ttk.Button(
                mem_row,
                text=f"{level.title()} ({tokens})",
                command=lambda m=level: self.backend.update_settings(memory=m),
            ).pack(side="left", expand=True, fill="x", padx=3)

        ctx_head = tk.Frame(win, bg=p["surface"])
        ctx_head.pack(fill="x")
        tk.Label(ctx_head, text="Context Budget", bg=p["surface"], fg=p["text"], font=("Segoe UI", 10, "bold")).pack(side="left")
        ctx_lbl = tk.Label(ctx_head, text=f"{ctx.get('used', 0)} / {ctx.get('budget', 3584)} tokens", bg=p["muted"], fg=p["text"], font=("Consolas", 9), padx=6, pady=2)
        ctx_lbl.pack(side="right")

        ctx_bar = ttk.Progressbar(win, maximum=100, value=min(100, (ctx.get("used", 0) / max(1, ctx.get("budget", 3584))) * 100))
        ctx_bar.pack(fill="x", pady=(6, 4))
        exchanges_lbl = tk.Label(win, text=f"{ctx.get('exchanges', 0)} exchange(s) in active window", bg=p["surface"], fg=p["text_muted"], font=("Segoe UI", 8), anchor="w")
        exchanges_lbl.pack(fill="x", pady=(0, 12))

        tk.Label(win, text="Rolling Conversation Summary", bg=p["surface"], fg=p["text"], font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x", pady=(0, 4))
        summary_text = tk.Text(win, height=5, wrap="word", bg=p["bg"], fg=p["text"], font=("Segoe UI", 9), bd=1, relief="solid")
        summary_text.insert("1.0", ctx.get("summary") or "No summary yet \u2014 older messages haven't been compacted.")
        summary_text.configure(state="disabled")
        summary_text.pack(fill="x", pady=(0, 12))

        tk.Label(win, text="Connected MCP Tools", bg=p["surface"], fg=p["text"], font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x", pady=(0, 4))
        tools_txt = "\n".join(f"\u2022 {t['name']}: {t.get('description', '')}" for t in self.state.get("tools", [])) or "None"
        tk.Label(win, text=tools_txt, bg=p["surface"], fg=p["text_muted"], font=("Segoe UI", 9), justify="left", anchor="w", wraplength=450).pack(fill="x")

        clear_btn = ttk.Button(
            win,
            text="Clear chat memory",
            command=self._clear_memory_from_settings,
        )
        clear_btn.pack(fill="x", pady=(12, 0))

        self._settings_widgets = {
            "temp_var": temp_var,
            "temp_lbl": temp_lbl,
            "ctx_lbl": ctx_lbl,
            "ctx_bar": ctx_bar,
            "exchanges_lbl": exchanges_lbl,
            "summary_text": summary_text,
        }

    def _clear_memory_from_settings(self) -> None:
        if not messagebox.askyesno(
            "Clear chat memory",
            "Clear the conversation and rolling summary?\nSaved notes will remain unchanged.",
            parent=self._settings_win,
        ):
            return
        self.voice.stop_speaking()
        self.voice.stop_listening()
        self.backend.reset_chat()

    # --- Event Loop Polling -------------------------------------------------
    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.backend.events.get_nowait()
                self._handle_event(kind, payload)
        except queue.Empty:
            pass
        self.root.after(25, self._poll_events)

    def _on_start_ollama(self) -> None:
        self.start_ollama_btn.configure(state="disabled")
        self.banner_lbl.configure(text="Starting Ollama in the background...")
        self.backend.start_ollama()

    def _handle_event(self, kind: str, payload) -> None:
        p = PALETTES[self.theme]
        if kind == "ollama_status":
            self.start_ollama_btn.configure(state="normal")
            if not payload["reachable"]:
                self.status_dot.configure(fg=p["danger"])
                self.banner_lbl.configure(text="Ollama is offline. Click 'Start Ollama' or open the Ollama app, then Recheck.")
                self.start_ollama_btn.pack(side="right", padx=(0, 6))
                self._ollama_banner_visible = True
                if not getattr(self, "_talk_visible", False):
                    self.banner.grid(row=1, column=0, sticky="ew")
            elif not payload["model_installed"]:
                self.status_dot.configure(fg=p["danger"])
                self.banner_lbl.configure(text=f"Model '{payload['model']}' not installed. Run: ollama pull {payload['model']}")
                self.start_ollama_btn.pack_forget()
                self._ollama_banner_visible = True
                if not getattr(self, "_talk_visible", False):
                    self.banner.grid(row=1, column=0, sticky="ew")
            else:
                self.status_dot.configure(fg=p["online"])
                self._ollama_banner_visible = False
                self.banner.grid_forget()

        elif kind == "chat_token":
            self._streamed_any_token = True
            if getattr(self, "_talk_busy", False):
                self._talk_reply_text += payload
                self._append_talk_text(payload, "talk_body")
                self.talk_status.configure(text="Answering...")
                self.talk_orb.configure(text="\u25cc")
                return
            self._append_assistant_chunk(payload)
            if self.voice_enabled:
                self._voice_streamed = True
                self.voice.speak_chunk(payload)

        elif kind == "chat_tool_call":
            if getattr(self, "_talk_busy", False):
                self._append_talk_text(f"[tool] {payload['name']}\n", "talk_body")
                return
            if self._streamed_any_token:
                self._append_chat_text("\n", "assistant_body")
                self._streamed_any_token = False
            self._append_tool_line(f"[tool] {payload['name']}({json.dumps(payload['arguments'], ensure_ascii=False)})")

        elif kind == "chat_tool_result":
            if getattr(self, "_talk_busy", False):
                return
            first = (payload.get("result") or "").splitlines()[0] if payload.get("result") else ""
            self._append_tool_line(f"  [result] {first[:140]}")

        elif kind == "chat_notice":
            if getattr(self, "_talk_busy", False):
                self._append_talk_text(f"[{payload}]\n", "talk_body")
                return
            self._append_chat_text(f"[{payload}]\n", "notice")

        elif kind == "chat_done":
            if getattr(self, "_talk_busy", False):
                if not self._talk_reply_text and payload.get("reply"):
                    self._append_talk_text(payload["reply"], "talk_body")
                self._append_talk_text("\n", "talk_body")
                if self.voice_enabled and payload.get("reply"):
                    self.voice.speak(payload["reply"])
                    self.talk_status.configure(text="Speaking...")
                    self.talk_orb.configure(text="\u25c9")
                    word_count = len(payload["reply"].split())
                    speaking_ms = max(3000, int(word_count / 2.5 * 1000))
                    if getattr(self, "_talk_speech_after_id", None) is not None:
                        self.root.after_cancel(self._talk_speech_after_id)
                    self._talk_speech_after_id = self.root.after(
                        speaking_ms,
                        lambda: (
                            self.talk_status.configure(text="Ready"),
                            self.talk_orb.configure(text="\u25cf"),
                            setattr(self, "_talk_speech_after_id", None),
                        ),
                    )
                else:
                    self.talk_status.configure(text="Ready")
                    self.talk_orb.configure(text="\u25cf")
                ctx = payload.get("context", {})
                self._update_context_ui(ctx)
                self._talk_busy = False
                self._set_streaming(False)
                if payload.get("used_tools"):
                    self._refresh_notes()
                return
            if not self._streamed_any_token and payload.get("reply"):
                self._append_assistant_chunk(payload["reply"])
            if self.voice_enabled and payload.get("reply"):
                if self._voice_streamed:
                    self.voice.flush_speech()
                else:
                    self.voice.speak(payload["reply"])
            stats = payload.get("stats") or {}
            n, ns = stats.get("eval_count"), stats.get("eval_duration")
            tps = f"{round(n / (ns / 1e9), 1)} tok/s" if n and ns else ""
            ctx = payload.get("context", {})
            footer = f"({tps + '  \u2022  ' if tps else ''}~{ctx.get('used', 0)}/{ctx.get('num_ctx', 4096)} ctx tokens)"
            self._append_chat_text(f"\n{footer}\n\n", "meta_footer")
            self._update_context_ui(ctx)
            self._set_streaming(False)
            if payload.get("used_tools"):
                self._refresh_notes()

        elif kind == "chat_cancelled":
            if getattr(self, "_talk_busy", False):
                self._append_talk_text("\n[Stopped]\n", "talk_body")
                self._talk_busy = False
                self.talk_status.configure(text="Stopped")
                self.talk_orb.configure(text="\u25cf")
                self._set_streaming(False)
                return
            self._append_chat_text("\n[Generation stopped]\n\n", "notice")
            self._update_context_ui(payload.get("context", {}))
            self._set_streaming(False)

        elif kind == "chat_error":
            if getattr(self, "_talk_busy", False):
                self._append_talk_text(f"\n[Error] {payload}\n", "talk_body")
                self._talk_busy = False
                self.talk_status.configure(text="Error")
                self.talk_orb.configure(text="\u25cf")
                self._set_streaming(False)
                return
            self._append_chat_text(f"\n[Error] {payload}\n\n", "error_msg")
            self._set_streaming(False)

        elif kind == "chat_reset":
            self.chat_text.configure(state="normal")
            self.chat_text.delete("1.0", "end")
            self.chat_text.configure(state="disabled")
            self._show_welcome(True)
            self._update_context_ui(payload.get("context", {}))

        elif kind == "notes_loaded":
            self._render_notes(payload["notes"], payload["query"])

        elif kind == "notes_error":
            messagebox.showerror("Notes error", str(payload), parent=self.root)

        elif kind == "note_added":
            self.add_note_text.delete("1.0", "end")
            self.add_tags_entry.delete(0, "end")
            self.add_note_frame.grid_forget()
            self._refresh_notes()

        elif kind == "note_add_error":
            messagebox.showerror("Could not save note", str(payload), parent=self.root)

        elif kind == "settings_updated":
            self.state["settings"] = payload["settings"]
            self._update_context_ui(payload["context"])
            self._update_hint_line()
            if self._settings_win and self._settings_win.winfo_exists():
                t = float(payload["settings"].get("temperature", 0.7))
                self._settings_widgets["temp_var"].set(t)
                self._settings_widgets["temp_lbl"].configure(text=f"{t:.1f}")

    def _on_close(self) -> None:
        self.voice.stop_speaking()
        self.voice.stop_listening()
        self.backend.shutdown()
        self.root.destroy()


def _prepare_windows() -> None:
    # pythonw.exe sets stdout/stderr to None; keep writable streams so libraries don't fail
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("GemmaNotes.Assistant")
        except Exception:
            pass


def _create_app_icon(root: tk.Tk) -> tk.PhotoImage | None:
    """Create a crisp 32x32 green 'G' taskbar/titlebar icon without external files."""
    try:
        img = tk.PhotoImage(master=root, width=32, height=32)
        bg = "#256347"
        fg = "#FFFFFF"
        # Rounded 32x32 badge
        for y in range(32):
            for x in range(32):
                dx = min(x, 31 - x)
                dy = min(y, 31 - y)
                if dx + dy >= 4:
                    img.put(bg, (x, y))
        # Pixel-drawn centered 'G'
        glyph = [
            "  XXXXXX  ",
            " XX    XX ",
            "XX        ",
            "XX        ",
            "XX   XXXX ",
            "XX     XX ",
            " XX    XX ",
            "  XXXXXX  ",
        ]
        ox, oy = 11, 12
        for r, row in enumerate(glyph):
            for c, ch in enumerate(row):
                if ch == "X":
                    img.put(fg, (ox + c, oy + r))
        return img
    except tk.TclError:
        return None


def main() -> None:
    _prepare_windows()
    p = argparse.ArgumentParser(description="Launch the native Gemma Notes Assistant desktop app.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag (default: %(default)s)")
    p.add_argument("--data-dir", default=str(ROOT / "data"), help="where notes and the session are stored")
    p.add_argument("--fresh", action="store_true", help="ignore the saved conversation")
    args = p.parse_args()

    backend = DesktopBackend(model=args.model, data_dir=Path(args.data_dir), fresh=args.fresh)
    try:
        initial_state = backend.start()
    except Exception as exc:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Startup failed", f"Could not start Gemma Notes Assistant:\n{exc}")
        root.destroy()
        return

    root = tk.Tk()
    GemmaDesktopApp(root, backend, initial_state)
    root.mainloop()


if __name__ == "__main__":
    main()
