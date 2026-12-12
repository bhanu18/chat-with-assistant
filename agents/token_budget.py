"""Count final chat payloads, preferably with the serving model's chat template."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import tiktoken

from configs.context import ContextConfig

logger = logging.getLogger(__name__)

# Cache identity and checksum from the pinned tiktoken cl100k_base constructor.
# Do not let estimate() implicitly download tokenizer data on the worker loop.
_ENCODING_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
_ENCODING_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"


def _cached_encoding_available() -> bool:
    directory = os.getenv("TIKTOKEN_CACHE_DIR", os.getenv("DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache")))
    if not directory:
        return False  # Empty cache setting makes tiktoken download on every load.
    path = Path(directory) / hashlib.sha1(_ENCODING_URL.encode()).hexdigest()
    try:
        # The vocabulary is ~1.7 MB. Bound reads of corrupt/unexpected cache files.
        with path.open("rb") as source:
            data = source.read(2_000_001)
        return len(data) <= 2_000_000 and hashlib.sha256(data).hexdigest() == _ENCODING_SHA256
    except OSError:
        return False


class ContextBudgetError(RuntimeError):
    """An inference request cannot fit without discarding required content."""


@dataclass(frozen=True)
class TokenCount:
    tokens: int
    method: str


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


@lru_cache(maxsize=1)
def _encoding():
    # Cache None as well as success: lru_cache alone does not cache exceptions.
    if not _cached_encoding_available():
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        logger.info("Cached tokenizer unavailable; using byte estimates until worker restart")
        return None


def estimate(value: Any) -> int:
    text = value if isinstance(value, str) else dump(value)
    # The byte floor protects non-Latin text; the tokenizer protects code,
    # punctuation, and dense identifiers. This is not the serving tokenizer.
    byte_floor = math.ceil(len(text.encode("utf-8")) / 2)
    try:
        encoding = _encoding()
        if encoding is not None:
            return max(byte_floor, math.ceil(len(encoding.encode(text, disallowed_special=())) * 1.3))
    except Exception:
        pass
    # No usable local tokenizer: byte-level upper estimate, without a download.
    return len(text.encode("utf-8"))


def clip(text: str, budget: int) -> str:
    if estimate(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate(text[:mid]) <= max(0, budget):
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def payload_estimate(payload: dict) -> TokenCount:
    messages = payload.get("messages", [])
    count = estimate({"messages": messages, "tools": payload.get("tools", []),
                      "tool_choice": payload.get("tool_choice"),
                      "chat_template_kwargs": payload.get("chat_template_kwargs", {})})
    # Media expansion is provider-specific; do not pretend base64 is text tokens.
    media = 0
    clean = []
    for message in messages:
        row = dict(message)
        if isinstance(row.get("content"), list):
            blocks = []
            for block in row["content"]:
                if isinstance(block, dict) and block.get("type") in {"image_url", "image", "video_url", "video"}:
                    media += 8192 if "video" in block["type"] else 4096
                    blocks.append({"type": "text", "text": "[media]"})
                else:
                    blocks.append(block)
            row["content"] = blocks
        clean.append(row)
    if media:
        count = estimate({"messages": clean, "tools": payload.get("tools", [])})
    return TokenCount(count + media + 256 + 24 * len(messages), "estimated")


class TokenCounter:
    def __init__(self, config: ContextConfig, base_url: str = "", api_key: str = ""):
        self.config = config
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.headers = {"Authorization": "Bearer " + api_key} if api_key else {}
        self.unavailable_until = 0.0
        self.cache: dict[str, TokenCount] = {}

    def _key(self, payload: dict) -> str:
        return hashlib.sha256(dump(payload).encode()).hexdigest()

    def _fallback(self, payload: dict) -> TokenCount:
        return payload_estimate(payload)

    def _eligible(self, payload: dict) -> bool:
        # /apply-template alone does not measure vision encoder expansion.
        return bool(self.base_url) and self.config.tokenizer_mode == "auto" and time.monotonic() >= self.unavailable_until and not any(
            isinstance(m.get("content"), list) and any(isinstance(b, dict) and b.get("type") in {"image", "image_url", "video", "video_url"} for b in m["content"])
            for m in payload.get("messages", [])
        )

    def _remember(self, key: str, tokens: list) -> TokenCount:
        result = TokenCount(len(tokens), "server_template")
        if len(self.cache) >= 64:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = result
        return result

    async def count(self, payload: dict) -> TokenCount:
        key = self._key(payload)
        if key in self.cache:
            return self.cache[key]
        if self._eligible(payload):
            try:
                async with httpx.AsyncClient(timeout=self.config.tokenizer_timeout, headers=self.headers, trust_env=False) as client:
                    response = await client.post(self.base_url + "/apply-template", json=payload)
                    response.raise_for_status()
                    prompt = response.json()["prompt"]
                    if not isinstance(prompt, str):
                        raise ValueError("Non-text template")
                    response = await client.post(self.base_url + "/tokenize", json={"content": prompt, "add_special": False, "parse_special": True})
                    response.raise_for_status()
                    tokens = response.json()["tokens"]
                    if not isinstance(tokens, list):
                        raise ValueError("Invalid tokenizer response")
                    return self._remember(key, tokens)
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                self.unavailable_until = time.monotonic() + 60
                logger.info("Tokenizer unavailable; using conservative estimates for 60 seconds")
        return self._fallback(payload)

    def count_sync(self, payload: dict) -> TokenCount:
        key = self._key(payload)
        if key in self.cache:
            return self.cache[key]
        if self._eligible(payload):
            try:
                with httpx.Client(timeout=self.config.tokenizer_timeout, headers=self.headers, trust_env=False) as client:
                    response = client.post(self.base_url + "/apply-template", json=payload)
                    response.raise_for_status()
                    prompt = response.json()["prompt"]
                    if not isinstance(prompt, str):
                        raise ValueError("Non-text template")
                    response = client.post(self.base_url + "/tokenize", json={"content": prompt, "add_special": False, "parse_special": True})
                    response.raise_for_status()
                    tokens = response.json()["tokens"]
                    if not isinstance(tokens, list):
                        raise ValueError("Invalid tokenizer response")
                    return self._remember(key, tokens)
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                self.unavailable_until = time.monotonic() + 60
        return self._fallback(payload)

    def validate(self, payload: dict, count: TokenCount) -> None:
        completion = payload.get("max_completion_tokens", payload.get("max_tokens", 4096))
        budget = self.config.prompt_budget(int(completion))
        if count.tokens > budget:
            raise ContextBudgetError(f"Context needs {count.tokens} tokens ({count.method}); prompt budget is {budget}. Please narrow the request or send a smaller document excerpt.")
