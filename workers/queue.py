"""Take run ids from Redis and write the model's answer back."""

from __future__ import annotations

import asyncio
import logging
import os

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite import AsyncSqliteStore

from agents import (
    LlamaCppError,
    build_agent,
    complete_chat,
    ensure_model_available,
    client as open_client,
)
from agents.reply import checkpoint_serializer
from agents.proactive import run_background
from jobs.proactive import IDLE_KEY
from jobs.store import _client, BLPOP_TIMEOUT_SEC
from configs import GENERATION_TIMEOUT_SEC, load_config
from jobs import (
    claim_run,
    close_redis,
    connect,
    get_run,
    mark_done,
    mark_error,
    read_job,
    take_run,
)
from tools import load_tools
from tools.gmail import save_approved
from tools.gmail_auth import protected_chat
from langsmith import tracing_context
from tools.memory import seed_memory

logger = logging.getLogger(__name__)


async def _still_open(run_id: str) -> bool:
    run = await get_run(run_id)
    return run is not None and run["status"] != "cancelled"


async def process_run(run_id: str, config, agent, client, store) -> None:
    if not await claim_run(run_id):
        return
    job = await read_job(run_id)
    if job is None:
        if await _still_open(run_id):
            await mark_error(run_id, "Model error:\nThat run had no message to answer.")
        return
    uid = job.get("user_id")
    if job["job_type"] == "gmail_save":
        answer = "Invalid Gmail approval."
        if uid and job["private"] and uid == job["chat_id"]:
            answer = await save_approved(uid, job["content"])
        if await _still_open(run_id):
            await mark_done(run_id, answer)
        return
    private_history = bool(uid and job["private"] and protected_chat(config["data_dir"], uid))
    if private_history:
        with tracing_context(enabled=False):
            await _answer(run_id, job, config, agent, client, store)
    else:
        await _answer(run_id, job, config, agent, client, store)


async def _answer(run_id, job, config, agent, client, store):
    if job["job_type"] in {"proactive", "delivered"}:
        try:
            answer = await run_background(run_id, job, config, agent, client, store)
        except Exception as exc:
            logger.warning("Background job %s failed (%s)", job["job_type"], type(exc).__name__)
            answer = ""
        if await _still_open(run_id):
            await mark_done(run_id, answer)
        return
    try:
        answer = await complete_chat(
            job["content"],
            job["chat_id"],
            user_id=job.get("user_id"),
            private=bool(job.get("private")),
            run_id=run_id,
        )
    except LlamaCppError as exc:
        if await _still_open(run_id):
            await mark_error(run_id, f"Model error:\n{exc}")
        return
    if not await _still_open(run_id):
        return
    await mark_done(run_id, answer)


async def serve() -> None:
    config = load_config()
    await connect(config["redis_url"])
    client = open_client(
        model=config["llama_cpp_model"],
        base_url=config["openai_base_url"],
        api_key=config["lm_api_token"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"],
        timeout=GENERATION_TIMEOUT_SEC,
        max_retries=0,
        use_responses_api=False,
        context_config=config["context_config"],
    )
    try:
        served = ensure_model_available(
            client,
            base_url=config["openai_base_url"],
            model=config["llama_cpp_model"],
            api_token=config["lm_api_token"],
        )
        if served != config["llama_cpp_model"]:
            logger.info("Server model id is %s", served)
            client.model_name = served
        tools = await load_tools(config["data_dir"])
        checkpoint_path = config["data_dir"] / "checkpoints.sqlite"
        memory_path = config["data_dir"] / "memory.sqlite"
        async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as checkpointer:
            checkpointer.serde = checkpoint_serializer()
            async with AsyncSqliteStore.from_conn_string(str(memory_path)) as store:
                await store.setup()
                await seed_memory(store, config["data_dir"], config["owner_id"])
                agent = build_agent(
                    client,
                    tools,
                    config["system_prompt"],
                    api_token=config["lm_api_token"],
                    checkpointer=checkpointer,
                    store=store,
                    context_tokens=config["context_tokens"],
                    context_config=config["context_config"],
                )
                logger.info("Worker waiting for runs (%s tools)", len(tools))
                while True:
                    if config["proactive"].enabled:
                        await _client().set(IDLE_KEY, "1", ex=BLPOP_TIMEOUT_SEC + 2)
                    run_id = await take_run()
                    if run_id is None:
                        continue
                    try:
                        if config["proactive"].enabled:
                            await _client().delete(IDLE_KEY)
                        await process_run(run_id, config, agent, client, store)
                    except Exception:
                        logger.exception("run %s failed before it could be saved", run_id)
                        if await _still_open(run_id):
                            await mark_error(run_id, "Model error:\nThe worker failed while answering.")
    finally:
        await close_redis()
        await client.root_async_client.close()


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )
    os.environ.setdefault("LANGSMITH_TRACING", "false")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
    asyncio.run(serve())


if __name__ == "__main__":
    main()
