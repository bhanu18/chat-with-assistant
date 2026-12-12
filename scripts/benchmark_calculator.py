"""Replay synthetic calls offline, or use --live-final for the final request only."""
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore

from agents.agent import build_agent, complete_chat
from agents.model_client import client
from agents.reply import checkpoint_serializer
from configs.context import ContextConfig
from logger.tool_log import configure_tool_log, log_call
from tools import LOCAL_TOOLS
from tools.code import configure_sandbox
from tools.common import json_tool

# Same sequence of outcomes as December 12. No production inputs or storage.
CASES = ["from math import sqrt", "[1].append(2)", "sum=2", "14+17",
         "[x+y for x in [1] for y in [2]]", "[x for x,y in [(1,2)]]",
         "4&3", "2+2", "x=2\nprint(x[0])", "3&1", "3 & 1"]


async def benchmark(live=False, duplicates=False, invalid=False):
    cases = ["4&3", "4 & 3", "4 & 3 # retry"] if duplicates else CASES
    arguments = [{}, {}, {"code": 3}, {"code": None}, {"code": "42"}] if invalid else [{"code": c} for c in cases]
    os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
    # Offline byte estimates overcount the framework prompt. Give both replay
    # images the same headroom so the test measures retries, not compaction.
    policy = ContextConfig() if live else ContextConfig(tokenizer_mode="estimate", context_tokens=65536)
    model = client(model=os.environ["LLAMA_CPP_MODEL"] if live else "test",
                   api_key=os.environ["LM_API_TOKEN"] if live else "unused",
                   base_url=os.environ["LLAMA_CPP_BASE_URL"].rstrip("/").removesuffix("/v1") + "/v1"
                   if live else "http://localhost:1/v1", context_config=policy,
                   use_responses_api=False, max_retries=0, timeout=180)
    transport = model.root_async_client._client._transport
    original = transport.handle_async_request
    requests = []

    async def replay(req):
        body = json.loads(req.content)
        names = [t["function"]["name"] for t in body["tools"]]
        i = len(requests)
        requests.append(names)
        if names == ["TelegramReply"] or i == len(arguments):
            print("Final budgets", body.get("max_completion_tokens", body.get("max_tokens")),
                  body.get("reasoning_budget_tokens"))
            if live:
                assert names == ["TelegramReply"]
                return await original(req)
            name, args = "TelegramReply", {"blocks": [{"text": "Unresolved."}]}
        else:
            name, args = "run_code", arguments[i]
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
        return httpx.Response(200, json={"id": "test", "created": 1, "model": "test", "object": "chat.completion",
                              "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]})

    with TemporaryDirectory() as directory, patch.object(transport, "handle_async_request", replay):
        root = Path(directory)
        configure_tool_log(root)
        configure_sandbox(root)
        async with (AsyncSqliteSaver.from_conn_string(":memory:") as saver,
                    AsyncSqliteStore.from_conn_string(":memory:") as store):
            saver.serde = checkpoint_serializer()
            await store.setup()
            calc = next(t for t in LOCAL_TOOLS if t.__name__ == "run_code")
            build_agent(model, [log_call(json_tool(calc))], "Use TelegramReply to answer.",
                        api_token="unused", checkpointer=saver, store=store, context_config=policy)
            started = time.monotonic()
            answer = await complete_chat("Calculate the total from the observations using run_code. "
                                         "Only report verified results. If data is missing say so.", 100)
            path = root / "tool_calls.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
            print(dict(ms=round(1000*(time.monotonic()-started)), requests=len(requests),
                       calls=len(rows), failures=sum(not json.loads(r["result"])["ok"] for r in rows),
                       tool_ms=sum(r["ms"] for r in rows), answer=answer[:300]))
    await model.root_async_client.close()
    model.root_client.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("agents.agent").setLevel(logging.INFO)
    asyncio.run(benchmark("--live-final" in sys.argv, "--duplicates" in sys.argv, "--invalid" in sys.argv))
