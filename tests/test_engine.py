import asyncio
import json

from assistant.engine import Assistant
from assistant.mcp_client import MCPToolbox
from assistant.settings import Settings
from fakes import FakeLLM

TOOL = '```tool\n{"name": "save_note", "arguments": {"text": "wifi is blue42"}}\n```'


def run(c):
    return asyncio.run(c)


def test_tool_loop_end_to_end_with_real_mcp(tmp_path):
    async def go():
        llm = FakeLLM([TOOL, "Saved your wifi note."])
        async with MCPToolbox(env={"NOTES_DB": str(tmp_path / "n.db")}) as tb:
            a = Assistant(llm, tb, Settings(), session_path=tmp_path / "s.json")
            tokens, events = [], []
            reply = await a.respond("remember wifi is blue42", tokens.append,
                                    lambda k, d: events.append(k))
            assert reply.text == "Saved your wifi note."
            assert "".join(tokens) == "Saved your wifi note."      # raw tool block never shown
            assert events == ["tool_call", "tool_result"]
            assert reply.tool_calls[0]["name"] == "save_note"
            # the 2nd model call must contain the tool result
            second_prompt = llm.calls[1][0]
            assert "[tool result: save_note]" in second_prompt[-1]["content"]
            assert "Saved note #1" in second_prompt[-1]["content"]
            # roles alternate user/assistant after the system message
            roles = [m["role"] for m in second_prompt[1:]]
            assert roles == ["user", "assistant", "user"]
            assert "save_note(text: string" in second_prompt[0]["content"]   # tools come from MCP
            assert "wifi is blue42" in await tb.call("list_notes", {})
    run(go())


def test_delete_note_requires_explicit_confirmation(tmp_path):
    preview = '```tool\n{"name": "delete_note", "arguments": {"note_id": 1, "confirmed": false}}\n```'
    confirmed = '```tool\n{"name": "delete_note", "arguments": {"note_id": 1, "confirmed": true}}\n```'

    async def go():
        llm = FakeLLM([preview, "Please confirm the deletion.", confirmed, "The note was deleted."])
        async with MCPToolbox(env={"NOTES_DB": str(tmp_path / "n.db")}) as tb:
            await tb.call("save_note", {"text": "Old appointment"})
            a = Assistant(llm, tb, Settings(), session_path=tmp_path / "s.json")

            first = await a.respond("delete note 1")
            assert "confirm" in first.text.lower()

            reply = await a.respond("yes, delete it")
            assert reply.text == "The note was deleted."
            assert "Old appointment" not in await tb.call("list_notes", {})

    run(go())


def test_bad_tool_call_gets_one_retry_then_answer(tmp_path):
    async def go():
        llm = FakeLLM(['```tool\n{broken\n```', "Sorry, answering directly."])
        a = Assistant(llm, None, Settings())
        reply = await a.respond("hi")
        assert reply.text == "Sorry, answering directly."
        assert "[tool error]" in llm.calls[1][0][-1]["content"]
    run(go())


def test_unknown_tool_and_missing_args_reported_to_model(tmp_path):
    async def go():
        llm = FakeLLM(['```tool\n{"name": "nope", "arguments": {}}\n```',
                       '```tool\n{"name": "save_note", "arguments": {}}\n```', "done"])
        async with MCPToolbox(env={"NOTES_DB": str(tmp_path / "n.db")}) as tb:
            a = Assistant(llm, tb, Settings())
            await a.respond("x")
            assert "unknown tool 'nope'" in llm.calls[1][0][-1]["content"]
            assert "missing argument(s): text" in llm.calls[2][0][-1]["content"]
    run(go())


def test_tool_loop_is_bounded():
    async def go():
        llm = FakeLLM([TOOL] * 10)        # model never stops calling tools
        class TB:                         # minimal toolbox stub
            tools = []
            def spec(self, n): return None
        a = Assistant(llm, TB(), Settings())
        reply = await a.respond("loop forever")
        assert len(llm.calls) == 4        # 3 tool steps + 1 forced final answer
        assert reply.text
    run(go())


def test_failed_model_call_leaves_history_valid():
    class Boom(FakeLLM):
        async def chat(self, *a, **k):
            from assistant.llm import LLMError
            raise LLMError("down")
    async def go():
        a = Assistant(Boom([]), None, Settings())
        try:
            await a.respond("hello")
        except Exception:
            pass
        assert a.memory.exchanges == []
    run(go())


def test_long_conversation_compacts_summarises_and_persists(tmp_path):
    async def go():
        def summ(msgs):
            return "SUMMARY: user's demo is on 14 December."
        # replies: normal answers; summariser prompts (start with "You maintain") get the summary
        def reply(messages):
            first = messages[0]["content"]
            if messages[0]["role"] == "user" and first.startswith("You maintain"):
                return "SUMMARY: user's demo is on 14 December."
            return "ok " + "filler " * 30
        s = Settings(num_ctx=1024, num_predict=128)
        llm = FakeLLM([reply] * 200)
        a = Assistant(llm, None, s, session_path=tmp_path / "s.json")
        events = []
        for i in range(25):
            await a.respond(f"message {i} " + "blah " * 40, on_event=lambda k, d: events.append(k))
        assert "compact" in events
        assert a.memory.summary.startswith("SUMMARY")
        # every prompt we ever sent stayed under the window
        assert all(sum(len(m["content"]) for m in msgs) / 3 < s.num_ctx
                   for msgs, _ in llm.calls)
        # restart: a new Assistant loads summary + recent exchanges
        b = Assistant(FakeLLM([]), None, Settings(), session_path=tmp_path / "s.json")
        assert b.load()
        assert b.memory.summary == a.memory.summary
        assert len(b.memory.exchanges) == len(a.memory.exchanges)
        assert b.settings.num_ctx == 1024
        data = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
        assert data["exchanges"][-1][0]["content"].startswith("message 24")
    run(go())


def test_oversized_user_message_is_truncated():
    async def go():
        llm = FakeLLM(["ok"])
        a = Assistant(llm, None, Settings(num_ctx=1024, num_predict=128))
        ev = []
        await a.respond("A" * 100_000, on_event=lambda k, d: ev.append(k))
        assert "truncated" in ev and len(llm.calls[0][0][1]["content"]) < 3000
    run(go())
