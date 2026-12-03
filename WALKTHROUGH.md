# 10-minute live walkthrough (suggested script)

Rehearse once with the model already loaded (first reply after launch is slow while the model loads).

| min | show | say |
|---|---|---|
| 0-1 | README diagram | Goal and constraints: 8 GB, iGPU, local only. Model choice and why that tag. |
| 1-3 | `run.ps1`, then chat: "remember that my locker code is 4821", "what notes mention locker?" | Model decides to call a tool; `[tool]` / `[result]` lines are the MCP round trip. |
| 3-4 | Quit, restart, "show me all my notes" | Notes survive (SQLite); conversation resumes (`data/session.json`). |
| 4-6 | `notes_server/server.py` and `mcp_client.py` side by side | Server publishes tools; client discovers and calls them. Prompt is generated from the discovered list. |
| 6-7 | `protocol.py` + `engine.py` loop | Text protocol, parsing, bounded loop, error feedback to the model. |
| 7-9 | `/memory short`, paste a few long messages, watch `[memory]` lines, `/summary` | Budget -> stub -> summarise -> cap. What is kept and what survives restarts. |
| 9-10 | `/preset precise` vs `/preset creative` with the same question; show `docs/tuning_examples.md` and benchmark table | Creativity vs reliability; window size vs RAM and speed. |

Likely questions to prepare: why prompt-based tool calling? why 3 chars/token? what if the summary is wrong?
why stdio transport? what does Ollama do when the prompt exceeds num_ctx? why `mcp<2`?
