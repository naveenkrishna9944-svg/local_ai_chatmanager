"""A scripted stand-in for the model so logic can be tested without Gemma."""
from assistant.llm import ChatResult


class FakeLLM:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)   # str, or callable(messages) -> str
        self.calls = []                # every message list we were asked about

    async def chat(self, messages, options, on_token=None):
        self.calls.append((messages, options))
        r = self.replies.pop(0) if self.replies else "ok"
        text = r(messages) if callable(r) else r
        if on_token:
            for i in range(0, len(text), 5):      # stream in small pieces
                on_token(text[i:i + 5])
        return ChatResult(text, {})
