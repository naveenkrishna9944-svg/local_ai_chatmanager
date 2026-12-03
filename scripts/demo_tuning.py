"""Generate REAL examples of the two tuning knobs by running your model.

    python scripts/demo_tuning.py                 # both parts, writes docs/tuning_examples.md
    python scripts/demo_tuning.py --part memory

Part 1 (creativity): same prompt, several temperatures, three random seeds each.
         Low temperature -> the three answers converge; high -> they diverge.
Part 2 (long-memory): a fact is stated, then ~20 unrelated exchanges push it out
         of a small window. We then ask about the fact under three settings.
The history is pre-filled (no model calls for the filler) so this stays fast.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant.engine import Assistant            # noqa: E402
from assistant.llm import DEFAULT_MODEL, OllamaLLM  # noqa: E402
from assistant.settings import Settings           # noqa: E402

PROMPTS = [
    "Suggest a name for a coffee shop run entirely by robots. Reply with just the name and one short sentence.",
    "Explain what a database index is. Two sentences.",
]
TEMPERATURES = [0.0, 0.7, 1.5]
SEEDS = [1, 2, 3]

FACT = "Quick fact for later: my project demo is on 14 December and my team is called Orbit."
QUESTION = "When is my project demo, and what is my team called?"
TOPICS = ["volcanoes", "bread baking", "chess openings", "tides", "jazz", "bicycles", "glaciers",
          "origami", "cricket", "coral reefs", "typography", "beekeeping", "monsoons", "tea",
          "satellites", "pottery", "rivers", "chess endgames", "mangroves", "lighthouses"]
MEMORY_CONFIGS = [
    ("short window, no summary", dict(num_ctx=1536, summarize=False)),
    ("short window + rolling summary", dict(num_ctx=1536, summarize=True)),
    ("long window (8192)", dict(num_ctx=8192, summarize=True)),
]


async def creativity(llm) -> str:
    lines = ["## 1. Creativity (temperature)\n",
             "Same prompt, same model, three different random seeds per temperature.\n"]
    for prompt in PROMPTS:
        lines.append(f"**Prompt:** {prompt}\n")
        for t in TEMPERATURES:
            lines.append(f"- temperature **{t}**")
            for seed in SEEDS:
                s = Settings(temperature=t, seed=seed, num_ctx=2048, num_predict=70)
                res = await llm.chat([{"role": "user", "content": prompt}], s.options())
                lines.append(f"  - seed {seed}: {res.text.strip()!r}")
        lines.append("")
    return "\n".join(lines)


def prefill(a: Assistant) -> None:
    def ex(u, r):
        return [{"role": "user", "content": u, "kind": "user"},
                {"role": "assistant", "content": r, "kind": "assistant"}]
    a.memory.exchanges = [ex(FACT, "Got it - I'll keep that in mind.")]
    for t in TOPICS:
        a.memory.exchanges.append(ex(
            f"Tell me something about {t}.",
            f"{t.capitalize()} is a broad subject. It has many interesting aspects worth exploring "
            "in more depth. People have studied it for a very long time. There is always more to learn."))


async def memory(llm) -> str:
    lines = ["## 2. Long-memory (context window)\n",
             f"A fact is stated first: *\"{FACT}\"*, followed by {len(TOPICS)} unrelated exchanges. "
             f"Then we ask: *\"{QUESTION}\"*\n",
             "| setting | history tokens before the question (est.) | window budget | answer | recalled both facts? |",
             "|---|---|---|---|---|"]
    for label, cfg in MEMORY_CONFIGS:
        s = Settings(temperature=0.0, seed=1, num_predict=80, **cfg)
        a = Assistant(llm, None, s)
        prefill(a)
        before = a.memory.tokens(a.system_prompt)
        reply = await a.respond(QUESTION)
        ok = all(k in reply.text.lower() for k in ("14 december", "orbit"))
        answer = reply.text.strip().replace("\n", " ").replace("|", "/")
        lines.append(f"| {label} | {before} | {s.history_budget} | {answer} | {'YES' if ok else 'NO'} |")
        note = f"summary after: {a.memory.summary!r}" if a.memory.summary else ""
        if note:
            lines.append(f"|  | | | *{note.replace('|', '/')}* | |")
    return "\n".join(lines) + "\n"


async def main_async(args) -> None:
    llm = OllamaLLM(args.model)
    await llm.ensure_model()
    parts = [f"# Tuning examples\n\nGenerated {date.today()} with `{args.model}` by `scripts/demo_tuning.py`. "
             "Outputs are real model output; rerun to regenerate.\n"]
    if args.part in ("creativity", "all"):
        print("running creativity demo ...", flush=True)
        parts.append(await creativity(llm))
    if args.part in ("memory", "all"):
        print("running memory demo ...", flush=True)
        parts.append(await memory(llm))
    text = "\n".join(parts)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    for st in (sys.stdout,):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--part", choices=["creativity", "memory", "all"], default="all")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "docs" / "tuning_examples.md"))
    asyncio.run(main_async(p.parse_args()))
