"""Validated context policy; environment overrides apply to this worker's model."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Generation:
    max_tokens: int
    temperature: float


@dataclass(frozen=True)
class ContextConfig:
    context_tokens: int = 32768
    reserved_completion_tokens: int = 8192
    safety_margin_tokens: int = 1024
    system_budget: int = 2000
    tools_budget: int = 2000
    memory_budget: int = 1000
    summary_budget: int = 2000
    recent_budget: int = 3000
    result_budget: int = 1500
    single_result_budget: int = 3000
    active_results_budget: int = 8000
    reduce_pressure: float = .70
    compact_pressure: float = .80
    aggressive_pressure: float = .90
    tokenizer_mode: str = "auto"
    tokenizer_timeout: float = 3.0
    offload_results: bool = True
    deduplicate_results: bool = True
    profiles: dict[str, Generation] = field(default_factory=lambda: {
        "general": Generation(4096, .7), "tool_selection": Generation(2048, .1),
        "reasoning": Generation(8192, .2), "coding": Generation(8192, .2),
        "research": Generation(4096, .3), "summarization": Generation(4096, .2),
    })

    def prompt_budget(self, completion: int = 0) -> int:
        return self.context_tokens - max(self.reserved_completion_tokens, completion) - self.safety_margin_tokens

    def validate(self) -> ContextConfig:
        for name, value in vars(self).items():
            if isinstance(value, int) and not isinstance(value, bool) and value <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 < self.reduce_pressure < self.compact_pressure < self.aggressive_pressure < 1:
            raise ValueError("Context pressure thresholds must be increasing between 0 and 1")
        if not 0 < self.result_budget <= self.single_result_budget <= self.active_results_budget:
            raise ValueError("Tool result budgets must be increasing and positive")
        if self.result_budget < 256 or self.summary_budget < 256:
            raise ValueError("Result and summary budgets must leave at least 256 tokens for references")
        if self.tokenizer_mode not in {"auto", "estimate"} or self.tokenizer_timeout <= 0:
            raise ValueError("Invalid tokenizer configuration")
        for profile in self.profiles.values():
            if profile.max_tokens <= 0 or not 0 <= profile.temperature <= 2 or self.prompt_budget(profile.max_tokens) < 1024:
                raise ValueError("Generation and context budgets leave insufficient prompt space")
        return self

    @classmethod
    def from_env(cls) -> ContextConfig:
        defaults = cls()
        values = {}
        for name, default in vars(defaults).items():
            if name == "profiles":
                continue
            key = "LLAMA_CPP_CONTEXT_TOKENS" if name == "context_tokens" else "CONTEXT_" + name.upper()
            raw = os.getenv(key)
            if raw is not None:
                values[name] = raw.lower() not in {"0", "false", "no", "off"} if isinstance(default, bool) else type(default)(raw)
        profiles = {}
        for name, default in defaults.profiles.items():
            prefix = "GENERATION_" + name.upper()
            profiles[name] = Generation(
                int(os.getenv(prefix + "_MAX_TOKENS", os.getenv("LLAMA_CPP_MAX_TOKENS", str(default.max_tokens)))),
                float(os.getenv(prefix + "_TEMPERATURE", os.getenv("LLAMA_CPP_TEMPERATURE", str(default.temperature)))),
            )
        return cls(**values, profiles=profiles).validate()
