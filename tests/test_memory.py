import asyncio

from assistant.memory import ConversationMemory, est_tokens, render_transcript


def ex(i, tool_text=None):
    msgs = [{"role": "user", "content": f"question {i} " + "x" * 200, "kind": "user"}]
    if tool_text:
        msgs.append({"role": "assistant", "content": "tool", "kind": "tool_call"})
        msgs.append({"role": "user", "content": tool_text, "kind": "tool_result", "tool": "list_notes"})
    msgs.append({"role": "assistant", "content": f"answer {i} " + "y" * 200, "kind": "assistant"})
    return msgs


def test_no_compaction_under_budget():
    m = ConversationMemory()
    m.exchanges = [ex(1), ex(2)]
    assert asyncio.run(m.compact("sys", 10_000)) is None


def test_stage1_stubs_old_tool_results_only():
    m = ConversationMemory()
    big = "N" * 3000
    m.exchanges = [ex(1, big), ex(2, big)]
    budget = m.tokens("sys") - 300            # slightly over -> stubbing is enough
    info = asyncio.run(m.compact("sys", budget))
    assert info["stubbed"] == 1 and info["dropped"] == 0
    assert "removed to save space" in m.exchanges[0][2]["content"]
    assert m.exchanges[1][2]["content"] == big     # latest exchange untouched


def test_stage2_drops_oldest_and_summarises_keeping_latest():
    m = ConversationMemory()
    m.exchanges = [ex(i) for i in range(10)]
    seen = {}

    async def summarizer(old, dropped):
        seen["n"] = len(dropped)
        seen["first"] = dropped[0][0]["content"][:10]
        return "User likes tea."

    budget = m.tokens("sys") // 2
    info = asyncio.run(m.compact("sys", budget, summarizer))
    assert info["summarised"] and seen["first"] == "question 0"      # oldest first
    assert m.exchanges[-1][0]["content"].startswith("question 9")   # newest kept
    assert m.exchanges[0][0]["kind"] == "user"                       # alternation intact
    assert m.summary == "User likes tea."
    assert m.tokens("sys") <= budget


def test_without_summarizer_history_is_just_dropped():
    m = ConversationMemory()
    m.exchanges = [ex(i) for i in range(10)]
    info = asyncio.run(m.compact("sys", m.tokens("sys") // 2))
    assert info["dropped"] > 0 and not info["summarised"] and m.summary == ""


def test_summary_cap():
    m = ConversationMemory()
    m.exchanges = [ex(i) for i in range(6)]

    async def huge(old, dropped):
        return "z" * 50_000

    asyncio.run(m.compact("sys", 600, huge))
    assert est_tokens(m.summary) <= 600 * 0.2 + 10


def test_never_drops_the_last_exchange():
    m = ConversationMemory()
    m.exchanges = [ex(1)]
    asyncio.run(m.compact("sys", 10))
    assert len(m.exchanges) == 1


def test_transcript_skips_tool_call_json():
    t = render_transcript([ex(1, "RESULT")])
    assert "question 1" in t and "RESULT" in t and "tool\n" not in t
