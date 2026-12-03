import pytest

from assistant.protocol import (BadToolCall, StreamFilter, ToolSpec,
                                build_system_prompt, parse_tool_call)


def test_fenced_tool_call():
    c = parse_tool_call('```tool\n{"name": "save_note", "arguments": {"text": "hi"}}\n```')
    assert c.name == "save_note" and c.arguments == {"text": "hi"}


def test_missing_closing_fence_and_trailing_text():
    c = parse_tool_call('```tool\n{"name": "list_notes", "arguments": {}}')
    assert c.name == "list_notes"


def test_json_fence_and_bare_json_fallbacks():
    assert parse_tool_call('```json\n{"name":"a","arguments":{}}\n```').name == "a"
    assert parse_tool_call('{"name":"a","arguments":{"x":1}}').arguments == {"x": 1}


def test_ordinary_json_is_not_a_tool_call():
    assert parse_tool_call('Here you go:\n```json\n{"name": "Bob", "age": 3}\n```') is None
    assert parse_tool_call("Just a normal answer.") is None


def test_malformed_block_raises():
    with pytest.raises(BadToolCall):
        parse_tool_call('```tool\n{"name": "save_note", "arguments": {oops}\n```')
    with pytest.raises(BadToolCall):
        parse_tool_call('```tool\n{"foo": 1}\n```')


def test_arguments_given_as_json_string():
    c = parse_tool_call('```tool\n{"name":"s","arguments":"{\\"text\\": \\"x\\"}"}\n```')
    assert c.arguments == {"text": "x"}


def _stream(chunks):
    out = []
    f = StreamFilter(out.append)
    for ch in chunks:
        f.feed(ch)
    return f, out


def test_stream_filter_hides_tool_block_even_when_split():
    f, out = _stream(["Sure. ``", "`to", "ol\n{\"name\":", "\"x\"}\n```"])
    assert "".join(out) == "Sure. "


def test_stream_filter_passes_normal_text_and_flushes_partial_marker():
    f, out = _stream(["Use ``", "`tex", "t` blocks"])
    f.flush_rest()
    assert "".join(out) == "Use ```text` blocks"


def test_stream_filter_bare_json_held_until_flush():
    f, out = _stream(['{"a": ', "1}"])
    assert out == []
    f.flush_rest()
    assert "".join(out) == '{"a": 1}'


def test_system_prompt_lists_discovered_tools():
    spec = ToolSpec("save_note", "Save a note.\nMore.", {"properties": {"text": {"type": "string"},
                    "tags": {"type": "string"}}, "required": ["text"]})
    p = build_system_prompt([spec])
    assert "save_note(text: string, tags?: string) - Save a note." in p
    assert "tool" in p and "available tools" in p.lower()
    assert "Available tools" not in build_system_prompt([])
