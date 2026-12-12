"""Measure a captured request without replaying its tools or writing its history.

python -m scripts.benchmark_context --fixture data/postman/ferryman.request.json
Add --server to measure with the configured server's tokenizer, and
--summarize to permit isolated summary inference (never tool execution).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from langchain.agents.middleware import ModelRequest
from langchain.agents.structured_output import ToolStrategy
from langchain_openai.chat_models.base import _convert_dict_to_message

from agents.context_manager import ContextManager, ContextMiddleware
from agents.model_client import client
from agents.reply import TelegramReply
from agents.token_budget import TokenCounter
from configs.context import ContextConfig
from tools.firecrawl import _basic_wrappers


async def benchmark(path: Path, server: bool = False, summarize: bool = False) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    original = copy.deepcopy(payload)
    policy = replace(ContextConfig.from_env(), tokenizer_mode="auto" if server else "estimate")
    base_url = os.getenv("LLAMA_CPP_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    model = client(model=os.getenv("LLAMA_CPP_MODEL", "benchmark"), api_key=os.getenv("LM_API_TOKEN", "unused"),
                   base_url=base_url, use_responses_api=False, max_retries=0, context_config=policy)
    counter = TokenCounter(policy, base_url if server else "", os.getenv("LM_API_TOKEN", ""))
    manager = ContextManager(policy, counter)
    messages = [_convert_dict_to_message(row) for row in payload["messages"]]
    for index, message in enumerate(messages):
        message.id = f"fixture-{index}"
    system = next((m for m in messages if m.type == "system"), None)
    messages = [m for m in messages if m.type != "system"]
    before = await counter.count(payload)
    files = manager.results.artifacts(messages, {})
    state = {"messages": messages, "files": files}
    # Replay the captured registry plus the new middleware/wrapper schemas.
    # Wrapper targets are deliberately absent: this benchmark never executes tools.
    available = {t["function"]["name"]: t for t in payload.get("tools", []) if t["function"]["name"] != "TelegramReply"}
    for tool in ContextMiddleware(manager).tools:
        available[tool.name] = tool
    for tool in _basic_wrappers({name: None for name in available if name.startswith("firecrawl_")}):
        available[tool.name] = tool
    request = ModelRequest(model=model, system_message=system, messages=messages,
                           tools=list(available.values()),
                           state=state, runtime=SimpleNamespace(context=SimpleNamespace(chat_id="benchmark")),
                           response_format=ToolStrategy(TelegramReply))
    try:
        reduced, _, diagnostics = await manager.build_context(request, allow_summary=summarize)
        after = await counter.count(manager.payload(reduced))
        latest = next(m for m in reversed(messages) if m.type == "human")
        return {"before": {"tokens": before.tokens, "method": before.method, "messages": len(payload["messages"]), "tools": len(payload.get("tools", []))},
                "after": {"tokens": after.tokens, "method": after.method, "messages": len(reduced.messages) + 1,
                          "tools": diagnostics["selected_tools"]},
                "current_request_preserved": any(m.id == latest.id and m.content == latest.content for m in reduced.messages),
                "source_payload_unchanged": payload == original, "summary_mode": "model" if summarize else "extractive_fallback",
                "diagnostics": diagnostics}
    finally:
        await model.root_async_client.close()
        model.root_client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(benchmark(args.fixture, args.server, args.summarize)), indent=2))


if __name__ == "__main__":
    main()
