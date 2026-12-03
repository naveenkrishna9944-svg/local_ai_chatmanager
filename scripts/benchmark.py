"""Compare model tags on speed, memory and answer quality.

    python scripts/benchmark.py --models gemma3n:e2b
    python scripts/benchmark.py --models gemma3n:e2b gemma3n:e2b-it-q8_0 gemma4:e2b

Models must already be pulled (ollama pull <tag>). WARNING: on an 8 GB machine a
model bigger than ~4 GB will start swapping to disk and can make Windows crawl.
Close other apps first; that slowdown is itself a finding worth writing down.

Measures per model:
  * load time (first request)                * generation speed (tokens/s), prompt speed
  * memory Ollama reports holding (/api/ps)  * tool-call accuracy on 8 fixed requests
Quality is judged on tool-call accuracy (objective) plus three sample answers you can read.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from datetime import date
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant.llm import LLMError, OllamaLLM       # noqa: E402
from assistant.mcp_client import MCPToolbox          # noqa: E402
from assistant.protocol import BadToolCall, build_system_prompt, parse_tool_call  # noqa: E402
from assistant.settings import Settings              # noqa: E402

SPEED_PROMPTS = [
    "Explain how a hash table works in about 80 words.",
    "Give me three tips for studying effectively.",
    "Describe the water cycle briefly.",
]
QA = ["What is the capital of Australia?",
      "Explain recursion to a 10-year-old in two sentences.",
      "Is 221 a prime number? Show the check briefly."]
# (user request, expected tool or None, word that must appear in the arguments)
TOOL_CASES = [
    ("Remember that my locker code is 4821.", "save_note", "4821"),
    ("Please save a note: buy milk and eggs.", "save_note", "milk"),
    ("What notes do I have about milk?", "search_notes", "milk"),
    ("Find my note about the locker.", "search_notes", "locker"),
    ("Show me all my notes.", "list_notes", ""),
    ("List my notes please.", "list_notes", ""),
    ("What is the capital of France?", None, ""),
    ("Explain what a variable is in one sentence.", None, ""),
]


def judge(text: str, expected: str | None, keyword: str) -> bool:
    try:
        call = parse_tool_call(text)
    except BadToolCall:
        return False
    if expected is None:
        return call is None
    return bool(call and call.name == expected and keyword in json.dumps(call.arguments).lower())


async def unload(llm: OllamaLLM) -> None:
    async with httpx.AsyncClient(timeout=30) as c:
        await c.post(f"{llm.host}/api/generate", json={"model": llm.model, "keep_alive": 0})


async def bench(model: str, system_prompt: str, temperature: float, runs: int) -> dict:
    llm = OllamaLLM(model)
    await llm.ensure_model()
    s = Settings(temperature=0.0, num_ctx=4096, num_predict=128, seed=1)
    row: dict = {"model": model}

    first = await llm.chat([{"role": "user", "content": "Say hi."}], s.options(num_predict=8))
    row["load_s"] = round(first.stats.get("load_duration", 0) / 1e9, 1)

    gen, prompt_speed = [], []
    for p in SPEED_PROMPTS:
        r = await llm.chat([{"role": "user", "content": p}], s.options())
        st = r.stats
        if st.get("eval_count") and st.get("eval_duration"):
            gen.append(st["eval_count"] / (st["eval_duration"] / 1e9))
        if st.get("prompt_eval_count") and st.get("prompt_eval_duration"):
            prompt_speed.append(st["prompt_eval_count"] / (st["prompt_eval_duration"] / 1e9))
    row["gen_tps"] = round(statistics.mean(gen), 1) if gen else None
    row["prompt_tps"] = round(statistics.mean(prompt_speed), 1) if prompt_speed else None

    ps = [m for m in await llm.loaded_models() if m.get("name", "").startswith(model.split(":")[0])]
    if ps:
        row["ram_gb"] = round(ps[0].get("size", 0) / 1e9, 2)
        row["vram_gb"] = round(ps[0].get("size_vram", 0) / 1e9, 2)

    ts = Settings(temperature=temperature, num_ctx=4096, num_predict=160, seed=7)
    passed = total = 0
    failures = []
    for _ in range(runs):
        for user, expected, kw in TOOL_CASES:
            r = await llm.chat([{"role": "system", "content": system_prompt},
                                {"role": "user", "content": user}], ts.options())
            ok = judge(r.text, expected, kw)
            passed += ok
            total += 1
            if not ok:
                failures.append((user, r.text.strip()[:120]))
    row["tool_acc"] = f"{passed}/{total}"
    row["failures"] = failures

    row["qa"] = []
    for q in QA:
        r = await llm.chat([{"role": "user", "content": q}], s.options(num_predict=120))
        row["qa"].append((q, r.text.strip()))
    await unload(llm)
    return row


async def main_async(args) -> None:
    async with MCPToolbox() as tb:
        system_prompt = build_system_prompt(tb.tools)
    rows = []
    for m in args.models:
        print(f"benchmarking {m} ...", flush=True)
        try:
            rows.append(await bench(m, system_prompt, args.temperature, args.runs))
        except LLMError as e:
            print(f"  skipped: {e}")
    lines = [f"# Benchmark results\n\nRun {date.today()}. Tool-call test temperature = {args.temperature}, "
             f"{args.runs} run(s) of {len(TOOL_CASES)} requests. Fill in the machine description yourself "
             "(CPU, RAM, whether Ollama used the iGPU).\n",
             "| model | load (s) | generation tok/s | prompt tok/s | RAM held (GB) | of which GPU (GB) | tool-call accuracy |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['load_s']} | {r['gen_tps']} | {r['prompt_tps']} | "
                     f"{r.get('ram_gb', '?')} | {r.get('vram_gb', '?')} | {r['tool_acc']} |")
    for r in rows:
        lines.append(f"\n### {r['model']}\n")
        for q, a in r["qa"]:
            lines.append(f"- **{q}** -> {a!r}")
        if r["failures"]:
            lines.append("\nTool-call failures:")
            lines += [f"- {u!r} -> {t!r}" for u, t in r["failures"]]
    text = "\n".join(lines) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["gemma3n:e2b"])
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "docs" / "benchmark_results.md"))
    asyncio.run(main_async(p.parse_args()))
