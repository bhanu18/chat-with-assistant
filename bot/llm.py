from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from bot.config import Settings


class LlamaCppError(RuntimeError):
    pass


class LlamaCppClient:
    """Stateless streaming client for llama.cpp's OpenAI-compatible API."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.llama_cpp_base_url,
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def stream_chat(self, user_text: str) -> AsyncIterator[str]:
        """Yield text deltas for a single-turn (stateless) completion."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._settings.system_prompt},
            {"role": "user", "content": user_text},
        ]
        payload: dict[str, Any] = {
            "messages": messages,
            "stream": True,
            "temperature": self._settings.temperature,
            "max_tokens": self._settings.max_tokens,
        }
        if self._settings.llama_cpp_model:
            payload["model"] = self._settings.llama_cpp_model

        try:
            async with self._client.stream(
                "POST",
                "/v1/chat/completions",
                json=payload,
                headers={"Accept": "text/event-stream"},
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise LlamaCppError(
                        f"llama.cpp returned HTTP {response.status_code}: {body[:500]}"
                    )
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        if data == "[DONE]":
                            break
                        continue
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        yield text
        except httpx.RequestError as exc:
            raise LlamaCppError(
                f"Cannot reach llama.cpp at {self._settings.llama_cpp_base_url}: {exc}"
            ) from exc
