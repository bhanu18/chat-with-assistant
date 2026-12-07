import json

import httpx
import pytest

from bot.config import Settings
from bot.llm import LlamaCppClient, LlamaCppError


def _settings() -> Settings:
    from pathlib import Path

    return Settings(
        telegram_bot_token="x",
        owner_ids={1},
        llama_cpp_base_url="http://llama.test",
        llama_cpp_model="qwen",
        system_prompt="Be brief.",
        temperature=0.2,
        max_tokens=64,
        data_dir=Path("/tmp"),
    )


@pytest.mark.asyncio
async def test_stream_chat_yields_deltas(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        {"choices": [{"delta": {"content": "Hello"}}]},
        {"choices": [{"delta": {"content": " world"}}]},
    ]
    body = "\n".join(f"data: {json.dumps(c)}" for c in chunks) + "\ndata: [DONE]\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content.decode())
        assert payload["stream"] is True
        assert payload["messages"][1]["content"] == "hi"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    client = LlamaCppClient(_settings())
    await client._client.aclose()
    client._client = httpx.AsyncClient(
        base_url="http://llama.test",
        transport=transport,
        timeout=10.0,
    )

    parts = [p async for p in client.stream_chat("hi")]
    await client.aclose()
    assert "".join(parts) == "Hello world"


@pytest.mark.asyncio
async def test_stream_chat_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client = LlamaCppClient(_settings())
    await client._client.aclose()
    client._client = httpx.AsyncClient(
        base_url="http://llama.test",
        transport=httpx.MockTransport(handler),
        timeout=10.0,
    )

    with pytest.raises(LlamaCppError, match="HTTP 500"):
        async for _ in client.stream_chat("hi"):
            pass
    await client.aclose()
