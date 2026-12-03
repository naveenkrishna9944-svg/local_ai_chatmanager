# One-page note: what I learned, what broke, what surprised me

> DRAFT. The design lessons and the bugs below are real (they happened while building and testing). Everything in
> [BRACKETS] needs YOUR numbers/observations from running on your laptop - replace them, and rewrite the rest in
> your own words so you can defend it in the walkthrough.

## What I learned
- **Tool use is just text plus a loop.** The model never "runs" anything. It writes a JSON request, my code runs
  the tool through MCP, and the result goes back as the next message. MCP's value is that the client *discovers*
  the tools from the server, so tools and chat app are decoupled.
- **A context window is a hard budget, and the server fails quietly.** If a prompt is too big, Ollama silently cuts
  old tokens. So I measure the prompt myself and shrink history in stages (stub tool output -> summarise oldest
  exchanges -> cap the summary). Shrinking to 60% (not 99%) avoids paying for a summary on every turn.
- **Summaries are lossy; notes are not.** Facts that must never be lost belong in the notes store, not in a
  model-written summary. [Your result from `demo_tuning.py` part 2: did the summary keep the fact? ______]
- **Creativity and reliability trade off.** [Your tool-call accuracy at temperature 0.2 vs 1.0: ____ vs ____]

## What broke
- `pip install mcp` today installs **mcp 2.x**, which renamed `FastMCP`; the server crashed on import. Fix: pin
  `mcp<2`.
- The MCP server's request logging appeared inside the chat terminal. Fix: `log_level="WARNING"` on the server.
- Streaming printed the raw ```` ```tool ```` JSON to the user. Fix: a small stream filter that withholds anything that
  looks like a tool block (including when the marker is split across chunks).
- Blocking `input()` inside the async loop would freeze the MCP session; fixed with `asyncio.to_thread`.
- [Your own breakages on real hardware: ______]

## What surprised me
- [Speed: ___ tokens/s on CPU/iGPU; first reply after launch took ___ s (model load)]
- [Memory: Ollama held ___ GB for the model at num_ctx=___; what Task Manager showed: ___]
- [Quality: cases where Gemma ignored the tool format / chose the wrong tool: ______]
- [Size/precision comparison, if you ran it: ______ (a ~7 GB model on 8 GB RAM: ______)]

## What I'd do next
Semantic (embedding) search for notes; a "forget/delete note" tool with confirmation; measuring summary quality
more rigorously; streaming tool-call detection for models with native tool tokens.
