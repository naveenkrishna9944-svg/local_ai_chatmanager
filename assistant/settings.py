"""User-tunable behaviour: how creative, and how long-memory."""
from __future__ import annotations

from dataclasses import asdict, dataclass

# "Long-memory" = how many tokens the model may look at in one go (num_ctx).
# Bigger = remembers more verbatim, but uses more RAM and is slower per reply.
MEMORY_LEVELS = {"short": 2048, "medium": 4096, "long": 8192}

# "Creative" = how random the next-token choice is (temperature / top_p).
CREATIVITY_PRESETS = {
    "precise": {"temperature": 0.2, "top_p": 0.90},
    "balanced": {"temperature": 0.7, "top_p": 0.95},
    "creative": {"temperature": 1.2, "top_p": 0.98},
}

MIN_CTX, MAX_CTX = 1024, 32768


@dataclass
class Settings:
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 64
    num_ctx: int = 4096
    num_predict: int = 512      # max tokens in one reply
    seed: int | None = None     # fix for reproducible demos
    summarize: bool = True      # summarise dropped history (False = just drop it)

    # --- what the model server receives -------------------------------------
    def options(self, **override) -> dict:
        opts = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
        }
        if self.seed is not None:
            opts["seed"] = self.seed
        opts.update(override)
        return opts

    # --- context budget ------------------------------------------------------
    @property
    def reply_reserve(self) -> int:
        """Tokens kept free for the model's answer."""
        return min(self.num_predict, self.num_ctx // 4)

    @property
    def history_budget(self) -> int:
        """Most tokens we allow in the prompt (system + summary + history)."""
        return self.num_ctx - self.reply_reserve

    # --- setters used by the CLI / API --------------------------------------
    def set_temperature(self, value: float) -> None:
        self.temperature = max(0.0, min(2.0, float(value)))

    def set_memory(self, arg: str | int) -> None:
        arg = str(arg).strip().lower()
        n = MEMORY_LEVELS[arg] if arg in MEMORY_LEVELS else int(arg)
        self.num_ctx = max(MIN_CTX, min(MAX_CTX, n))

    def apply_preset(self, name: str) -> None:
        self.temperature = CREATIVITY_PRESETS[name]["temperature"]
        self.top_p = CREATIVITY_PRESETS[name]["top_p"]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)
