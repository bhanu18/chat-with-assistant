"""Export one bot model request locally, without inference or live DB writes."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from configs import load_config
from agents import build_agent, complete_chat, client as open_client
from agents.context_manager import ContextManager
from agents.reply import checkpoint_serializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite import AsyncSqliteStore
from tools import load_tools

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


def snapshot(source: Path, target: Path) -> None:
    # sqlite3's own context manager ends transactions, but does not close handles.
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst)


@contextmanager
def capture_request(model):
    """Capture the first prepared request, bypassing new summaries and inference.

    Saved summary events and request-only sanitation still apply. This export
    intentionally bypasses prompt-budget enforcement to permit inspecting an
    oversized request. The override exists only inside this isolated context.
    """
    captured = {}

    async def capture(messages, stop=None, **kwargs):
        captured.update(model._get_request_payload(messages, stop=stop, **kwargs))
        raise RuntimeError("Request captured; inference intentionally stopped")

    async def without_new_summary(manager, request, handler):
        return await handler(manager.prepare(request))

    original_generate = model._agenerate
    object.__setattr__(model, "_agenerate", capture)
    try:
        with (
            patch.object(ContextManager, "invoke", without_new_summary),
            patch.dict(os.environ, {"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"}),
        ):
            yield captured
    finally:
        object.__setattr__(model, "_agenerate", original_generate)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-id", type=int, help="Defaults to the first owner's private chat")
    parser.add_argument("--user-id", type=int)
    parser.add_argument("--group", action="store_true")
    args = parser.parse_args()
    config = load_config()
    chat_id = args.chat_id if args.chat_id is not None else config["owner_id"]
    user_id = args.user_id if args.user_id is not None else chat_id
    output = config["data_dir"] / "postman"
    model = open_client(
        model=config["llama_cpp_model"], base_url=config["openai_base_url"],
        api_key=config["lm_api_token"], temperature=config["temperature"],
        max_tokens=config["max_tokens"], max_retries=0, use_responses_api=False,
    )
    try:
        with capture_request(model) as captured, tempfile.TemporaryDirectory(prefix="postman-export-") as temp:
            temp_dir = Path(temp)
            for name in ("checkpoints.sqlite", "memory.sqlite"):
                snapshot(config["data_dir"] / name, temp_dir / name)
            with closing(sqlite3.connect(temp_dir / "checkpoints.sqlite")) as db:
                if not db.execute("SELECT 1 FROM checkpoints WHERE thread_id=? LIMIT 1", (str(chat_id),)).fetchone():
                    raise RuntimeError("No saved history for selected chat; specify --chat-id")
            tools = await load_tools(temp_dir)
            async with AsyncSqliteSaver.from_conn_string(str(temp_dir / "checkpoints.sqlite")) as saver:
                saver.serde = checkpoint_serializer()
                async with AsyncSqliteStore.from_conn_string(str(temp_dir / "memory.sqlite")) as store:
                    await store.setup()
                    build_agent(model, tools, config["system_prompt"], api_token=config["lm_api_token"],
                                checkpointer=saver, store=store, context_tokens=config["context_tokens"],
                                context_config=config["context_config"])
                    try:
                        await complete_chat(MESSAGE, chat_id, user_id=user_id, private=not args.group)
                    except Exception:
                        if not captured:
                            raise
    finally:
        await model.root_async_client.close()
        model.root_client.close()
    assert captured.get("tools"), "Expected bot tool definitions"
    assert captured["messages"][-1]["content"] == MESSAGE
    captured["stream"] = False
    description = (
        "Private local export of the selected Telegram chat, memory/profile, bot prompt and tool schemas. "
        "Uses saved history before any NEW automatic summarization; existing summaries remain. "
        "No inference or model tools were executed during export. Postman sends one model turn only; "
        "it does not execute returned tool calls. Set lm_api_token locally before sending."
    )
    collection = {
        "info": {"name": "Telegram bot — Silent Ferryman", "description": description,
                 "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json"},
        "variable": [{"key": "base_url", "value": config["openai_base_url"]},
                     {"key": "lm_api_token", "value": ""}],
        "item": [{"name": "Ferryman with bot tools and saved history", "request": {
            "method": "POST", "url": "{{base_url}}/chat/completions",
            "auth": {"type": "bearer", "bearer": [{"key": "token", "value": "{{lm_api_token}}", "type": "string"}]},
            "header": [{"key": "Content-Type", "value": "application/json"}],
            "body": {"mode": "raw", "raw": json.dumps(captured, ensure_ascii=False, indent=2),
                     "options": {"raw": {"language": "json"}}},
            "description": description,
        }}],
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("ferryman.postman_collection.json", collection), ("ferryman.request.json", captured)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(captured['messages'])} messages and {len(captured['tools'])} tool schemas to {output}")


if __name__ == "__main__":
    asyncio.run(main())
