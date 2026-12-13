"""Run the fixed ferryman prompt with isolated state, measuring the inline skill."""
import asyncio
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore

from agents.agent import build_agent, complete_chat
from agents.model_client import client
from agents.reply import checkpoint_serializer
from configs.context import ContextConfig
from logger.tool_log import configure_tool_log, log_call
from tools.code import async_run_code, configure_sandbox
from tools.common import json_tool

MESSAGE = "\r\n".join([
    "The Silent Ferryman’s Ledger",
    "Four travelers—Nadia, Omar, Priya, and Quentin—need to cross a river at night using one boat that holds at most two people. They have one lantern, which must be carried on every crossing (both ways).",
    "Each person rows at a fixed maximum speed, and when two people cross together, the boat moves at the speed of the slower person:",
    "Nadia: 1 minute", "Omar: 2 minutes", "Priya: 5 minutes", "Quentin: 10 minutes",
    "The Twist: The ferryman charges 1 silver coin per minute spent on the water, except whenever Nadia is in the boat, the ferryman waives 1 minute of the crossing time (minimum 0 minutes). Every traveler starts on the left bank, and all four must reach the right bank.",
    "Questions:",
    "What is the minimum total number of coins required to get everyone across?",
    "Write out the exact sequence of crossings (who goes, who returns, and the cost of each trip).",
    "If Quentin refuses to ever be on either riverbank alone with Nadia (even for an instant while the boat lands), does the minimum cost change? If so, what is the new minimum?",
])


async def benchmark():
    os.environ["LANGSMITH_TRACING"] = os.environ["LANGCHAIN_TRACING_V2"] = "false"
    cfg = ContextConfig.from_env()
    model = client(model=os.environ["LLAMA_CPP_MODEL"], api_key=os.environ["LM_API_TOKEN"],
                   base_url=os.environ["LLAMA_CPP_BASE_URL"].rstrip("/").removesuffix("/v1") + "/v1",
                   context_config=cfg, max_retries=0, use_responses_api=False, timeout=1800, seed=42)
    body = Path("skills/reasoning-verification/SKILL.md").read_text(encoding="utf-8").partition("\n---\n")[2].strip()
    requests = []
    usage = []

    async def measure(req):
        if not req.url.path.endswith("/chat/completions"):
            return
        payload = json.loads(req.content)
        requests.append(payload.get("max_completion_tokens"))
        if len(requests) != 1:
            return
        counter = model._context_counter
        count = await counter.count(payload)
        system = payload["messages"][0]
        if isinstance(system["content"], list):
            assert sum(body in b.get("text", "") for b in system["content"]) == 1
            system["content"] = [b for b in system["content"] if body not in b.get("text", "")]
        else:
            assert system["content"].count(body) == 1
            system["content"] = system["content"].replace("\n\n" + body, "")
        without = await counter.count(payload)
        print(dict(method=count.method, prompt=count.tokens, without_skill=without.tokens,
                   overhead=count.tokens-without.tokens, completion_limit=requests[0]), flush=True)

    async def record(response):
        if response.url.path.endswith("/chat/completions"):
            await response.aread()
            data = response.json()
            usage.append(data.get("usage", {}))
            print("round", len(usage), usage[-1], flush=True)

    hooks = model.root_async_client._client.event_hooks
    hooks["request"].append(measure)
    hooks["response"].append(record)
    try:
        with TemporaryDirectory() as directory:
            configure_sandbox(Path(directory))
            configure_tool_log(Path(directory))
            async with (AsyncSqliteSaver.from_conn_string(":memory:") as saver,
                        AsyncSqliteStore.from_conn_string(":memory:") as store):
                saver.serde = checkpoint_serializer()
                await store.setup()
                graph = build_agent(model, [log_call(json_tool(async_run_code))],
                                    Path("instruction.md").read_text(encoding="utf-8"), api_token=os.environ["LM_API_TOKEN"],
                                    checkpointer=saver, store=store, context_config=cfg)
                start = time.monotonic()
                answer = await complete_chat(MESSAGE, 100)
                state = await graph.aget_state({"configurable": {"thread_id": "100"}})
                calls = [c["name"] for m in state.values["messages"] for c in getattr(m, "tool_calls", [])]
                print(dict(seconds=round(time.monotonic()-start, 2), requests=len(requests),
                           completions=sum(u.get("completion_tokens", 0) for u in usage), tools=calls))
                print(answer)
    finally:
        await model.root_async_client.close()
        model.root_client.close()


if __name__ == "__main__":
    asyncio.run(benchmark())
