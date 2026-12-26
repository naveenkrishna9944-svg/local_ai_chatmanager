# Gemma Notes Assistant

A chatbot that runs **Google's Gemma E2B model entirely on your own Windows laptop** (no cloud, no paid
services) and can **take actions with tools** - saving, listing and searching notes - exposed through
**MCP (Model Context Protocol)**. Built for an 8 GB RAM laptop with integrated graphics.

```
 you ──► chat.py (terminal) ──► engine.py  ──HTTP──►  Ollama  ──►  Gemma E2B (local)
                                   │  ▲
              tool request (JSON)  │  │ tool result
                                   ▼  │
                             mcp_client.py ──stdio──► notes_server/server.py ──► data/notes.db (SQLite)
                                   │
                     memory.py: budget, summarise, persist ──► data/session.json
```

## Quick start (one command)

Prerequisites: Windows 10/11, [Python 3.10+](https://www.python.org/downloads/) (tick *Add to PATH*), and
[Ollama](https://ollama.com) (`winget install Ollama.Ollama`).

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

`run.ps1` creates a virtual environment, installs packages, starts Ollama, downloads the model on first run
(~4 GB) and opens the chat. Options: `-App` (standalone Desktop App, no browser), `-Ui` (Web UI in browser), `-Model <tag>`, `-Api` (HTTP server + Web UI), `-Fresh` (ignore saved conversation).

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -App
```

Once `.venv` is set up, you can open the app directly **without Command Prompt** by double-clicking `Gemma Notes.lnk` (or `Gemma Notes.pyw`). To also add shortcuts to your Desktop and Start Menu:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcut.ps1 -Desktop -StartMenu
```

<details><summary>Manual steps instead</summary>

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
ollama pull gemma3n:e2b
.\.venv\Scripts\python -m assistant.chat
```
</details>

## Which model?

Default is **`gemma3n:e2b`** (Gemma 3n "effective 2B", 4-bit). At the time of writing the Ollama library lists it
at roughly 3.8 GB, which fits in 8 GB RAM with Windows running. Gemma 4 E2B (`gemma4:e2b`) also exists, but its
Ollama build is listed at about 7.2 GB - too tight for 8 GB; try it with `-Model gemma4:e2b` only after closing
other apps, and expect swapping. Check the size on the model's Ollama page before pulling anything. The code is
model-agnostic: change the tag, nothing else.

Ollama uses the **CPU** on most integrated-graphics laptops; don't expect GPU speed-ups.

## Using it

```
you> remember that my locker code is 4821
  [tool] save_note({"text": "locker code is 4821"})
  [result] Saved note #1: locker code is 4821
assistant> Done - I've saved your locker code.
you> what notes mention locker?
you> show me all my notes
```

| command | what it does |
|---|---|
| `/preset precise\|balanced\|creative` | creativity presets (temperature + top_p) |
| `/temp 0.3` | temperature directly (0 = same answer every time, max 2) |
| `/memory short\|medium\|long\|6000` | context window: 2048 / 4096 / 8192 tokens, or any number |
| `/settings`, `/summary`, `/tools` | inspect state, rolling summary, MCP tools |
| `/reset` | forget the conversation (notes stay) |

Settings and conversation are saved in `data/` and restored on the next start.

### Voice

The Web UI has a **Mic** button for browser-based voice input and a **Voice** toggle for spoken replies.
Voice input uses continuous browser speech recognition (supported best in Chromium-based browsers) with live
interim text and automatic restart between phrases. It uses the browser locale when available, and spoken replies
use the browser's speech synthesis. The desktop app uses a local Whisper model for accurate continuous dictation,
with Windows speech recognition as a fallback. An individual assistant reply can also be replayed with its
**Speak** button.

## How it works

### Tools through MCP
`notes_server/server.py` is a real MCP server (official `mcp` SDK, stdio transport) with three tools:
`save_note`, `list_notes`, `search_notes`. Notes are rows in SQLite (`data/notes.db`) so they survive restarts.
`assistant/mcp_client.py` is the MCP **client**: it launches the server as a child process, **discovers the tools
from the server** (`list_tools`), and calls them (`call_tool`). The tool list in the system prompt is generated
from what the server publishes, so adding a tool to the server needs no change in the chat app.

### The model decides when to use a tool
Gemma 3n has no built-in tool-calling, so `protocol.py` defines a small text protocol: the system prompt lists the
tools and tells the model to reply with a fenced `tool` block containing JSON when it needs one. `engine.py`
parses it, runs the tool via MCP, appends the result as the next message, and asks the model again so it can
answer in plain language (max 3 tool steps per question). Malformed JSON, unknown tools and missing arguments are
reported back to the model once instead of crashing. A stream filter stops the raw JSON from being printed.

### Long conversations (`memory.py`)
The model only reads `num_ctx` tokens per request. Before every request the prompt is measured (estimated at
3 characters per token, deliberately pessimistic). If it exceeds the budget (`num_ctx` minus room for the reply):

1. **Stub** bulky tool outputs from older exchanges (one-line placeholder).
2. **Summarise** - drop the oldest *whole exchanges* and fold them into a rolling summary written by the model
   itself, keeping facts, names, dates, decisions and saved notes. History shrinks to 60% of the budget so this
   happens every few turns, not every turn (each summary is an extra model call).
3. **Cap** the summary at 20% of the budget.

Always kept: system prompt + tools, the summary, and the latest exchange. Across restarts: summary + recent
exchanges + settings (`data/session.json`, written atomically) and all notes (SQLite). The model can also use
notes as explicit long-term memory ("remember that ...").

### Tunable behaviour
- **Creativity** = `temperature` / `top_p`. Low: focused and repeatable. High: varied, but riskier (including
  for tool-call JSON - see the benchmark).
- **Long-memory** = `num_ctx`, the window size. Small: older turns get summarised sooner. Large: more verbatim
  history, more RAM, slower replies. (Changing it makes Ollama reload the model.)

Generate **real examples from your own model** (writes `docs/tuning_examples.md`):

```powershell
.\.venv\Scripts\python scripts\demo_tuning.py
```
Part 1 runs the same prompts at temperature 0 / 0.7 / 1.5 with three seeds each. Part 2 states a fact, buries it
under 20 unrelated exchanges, and asks about it under three settings (short window without summary, short window
with rolling summary, long window).

## Bonus features

**Network API** - other programs can talk to the assistant:
```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Api
curl.exe -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d "{\"message\": \"list my notes\"}"
```
Endpoints: `GET /health`, `GET|POST /settings`, `POST /chat`, `POST /reset` (interactive docs at `/docs`).
It listens on localhost only. To expose it to your network use `python -m assistant.api --host 0.0.0.0` **and** set
`$env:ASSISTANT_TOKEN = "something-long"`; clients then send `Authorization: Bearer <token>`.

**Model comparison** - speed, memory and quality per model tag:
```powershell
.\.venv\Scripts\python scripts\benchmark.py --models gemma3n:e2b
```
Reports load time, generation and prompt tokens/s, memory Ollama holds (`/api/ps`), and tool-call accuracy on
8 fixed requests (objective quality measure), plus sample answers. Writes `docs/benchmark_results.md`.
Warning: models that don't fit in RAM make Windows swap and crawl - close other apps first.

## Tests

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
```
26 tests cover the tool-call parser, stream filter, MCP round trip with notes persisting across a server restart,
memory compaction (all three stages), session restore, the tool loop with a scripted fake model, and the HTTP API.
**Important:** tests use a scripted stand-in for the model, so they prove the logic, not how well Gemma follows the
tool protocol. That is what `scripts/benchmark.py` measures on real hardware.

## Project layout

```
assistant/  chat.py (terminal UI)  engine.py (conversation + tool loop)  memory.py (long conversations)
            protocol.py (tool prompt + parser)  llm.py (Ollama client)  mcp_client.py  settings.py  api.py
notes_server/server.py            MCP server: the three note tools
scripts/    demo_tuning.py  benchmark.py
tests/      docs/      data/ (created at runtime)      run.ps1
```

## Known limits
- A 2B model sometimes ignores the tool format or picks the wrong tool; the retry message helps but doesn't fix
  everything. Lower temperature = more reliable tool calls.
- Token counts are estimates (3 chars/token); a very non-English conversation may use more tokens than estimated.
- Summaries are written by a small model and can lose or distort details - the notes store is the reliable memory.
- One conversation, one user. Search is keyword-based (no semantic search).

## Publishing to GitHub

```powershell
git init
git add .
git commit -m "Gemma notes assistant: local chat + MCP tools"
git branch -M main
git remote add origin https://github.com/<you>/gemma-notes-assistant.git
git push -u origin main
```
