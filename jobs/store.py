"""One Redis hash per run, and a FIFO list of run ids."""

from __future__ import annotations

import json
import secrets
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import redis
from redis.asyncio import Redis

QUEUE_KEY = "runs:queue"
RUN_TTL_SEC = 3600
POLL_INTERVAL_SEC = 0.5
BLPOP_TIMEOUT_SEC = 5
# The client default read timeout is 5s, the same as BLPOP. An empty queue
# then raises TimeoutError and the worker exits. The read must outlast the pop.
SOCKET_TIMEOUT_SEC = BLPOP_TIMEOUT_SEC + 5

_CLAIM_RUN = """
local status = redis.call('HGET', KEYS[1], 'status')
if status ~= 'queued' then
  return 0
end
redis.call('HSET', KEYS[1], 'status', 'running')
redis.call('EXPIRE', KEYS[1], ARGV[1])
return 1
"""

_CANCEL_RUN = """
local status = redis.call('HGET', KEYS[1], 'status')
if not status or status == 'done' or status == 'error' or status == 'cancelled' then
  return status or ''
end
redis.call('HSET', KEYS[1], 'status', 'cancelled')
redis.call('HDEL', KEYS[1], 'content')
redis.call('LREM', KEYS[2], 0, ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[2])
return status
"""

_redis: Redis | None = None


class RunTimeout(Exception):
    """The bot stopped polling. ``status`` is whatever the run still showed."""

    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


def _public_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.hostname or "redis"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host}{port}"


def ping_redis(url: str) -> None:
    """Fail startup when Redis is not accepting connections."""
    client = redis.Redis.from_url(url, socket_connect_timeout=3, decode_responses=True)
    try:
        client.ping()
    except Exception as exc:
        raise SystemExit(f"Cannot reach Redis at {_public_url(url)}: {exc}") from exc
    finally:
        client.close()


async def connect(url: str) -> None:
    global _redis
    client = Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=SOCKET_TIMEOUT_SEC,
    )
    try:
        await client.ping()
    except Exception as exc:
        await client.aclose()
        raise SystemExit(f"Cannot reach Redis at {_public_url(url)}: {exc}") from exc
    _redis = client


async def close_redis() -> None:
    global _redis
    client = _redis
    _redis = None
    if client is not None:
        await client.aclose()


def _client() -> Redis:
    if _redis is None:
        raise RuntimeError("Redis is not connected.")
    return _redis


def _key(run_id: str) -> str:
    return f"run:{run_id}"


async def submit_run(
    chat_id: int,
    content: str | list[dict[str, Any]],
    *,
    user_id: int | None,
    private: bool,
    job_type: str = "chat",
) -> str:
    run_id = secrets.token_hex(8)
    key = _key(run_id)
    pipe = _client().pipeline(transaction=True)
    pipe.hset(
        key,
        mapping={
            "status": "queued",
            "job_type": job_type,
            "chat_id": str(chat_id),
            "user_id": "" if user_id is None else str(user_id),
            "private": "1" if private else "0",
            "content": json.dumps(content, ensure_ascii=False),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    )
    pipe.expire(key, RUN_TTL_SEC)
    pipe.rpush(QUEUE_KEY, run_id)
    await pipe.execute()
    return run_id


async def get_run(run_id: str) -> dict[str, str] | None:
    data = await _client().hgetall(_key(run_id))
    if not data:
        return None
    return {
        "status": data.get("status", ""),
        "answer": data.get("answer", ""),
        "gmail_preview": data.get("gmail_preview", ""),
        "error": data.get("error", ""),
    }


async def wait_for_run(run_id: str, timeout: float) -> dict[str, str]:
    """Poll until the run is done or failed, or raise RunTimeout."""
    import asyncio
    import time

    started = time.monotonic()
    while True:
        run = await get_run(run_id)
        if run is None:
            return {"status": "error", "answer": "", "error": "That run is gone."}
        if run["status"] in {"done", "error"}:
            return run
        if time.monotonic() - started >= timeout:
            raise RunTimeout(run["status"] or "queued")
        await asyncio.sleep(POLL_INTERVAL_SEC)


async def take_run(timeout: int = BLPOP_TIMEOUT_SEC) -> str | None:
    try:
        item = await _client().blpop(QUEUE_KEY, timeout=timeout)
    except redis.TimeoutError:
        return None
    if not item:
        return None
    _queue, run_id = item
    return str(run_id)


async def read_job(run_id: str) -> dict[str, Any] | None:
    data = await _client().hgetall(_key(run_id))
    if not data or "content" not in data:
        return None
    raw_user = data.get("user_id") or ""
    try:
        user_id = int(raw_user) if raw_user else None
    except ValueError:
        user_id = None
    return {
        "chat_id": int(data["chat_id"]),
        "job_type": data.get("job_type", "chat"),
        "user_id": user_id,
        "private": data.get("private") == "1",
        "content": json.loads(data["content"]),
    }


async def claim_run(run_id: str) -> bool:
    """Mark a queued run running. A cancelled or finished run stays as it is."""
    claimed = await _client().eval(_CLAIM_RUN, 1, _key(run_id), str(RUN_TTL_SEC))
    return bool(claimed)


async def cancel_run(run_id: str) -> str:
    """Drop the body and leave the run cancelled. A finished run is left alone."""
    previous = await _client().eval(
        _CANCEL_RUN,
        2,
        _key(run_id),
        QUEUE_KEY,
        run_id,
        str(RUN_TTL_SEC),
    )
    return str(previous or "")


async def mark_done(run_id: str, answer: str) -> None:
    key = _key(run_id)
    await _client().hset(key, mapping={"status": "done", "answer": answer})
    await _client().hdel(key, "content")
    await _client().expire(key, RUN_TTL_SEC)


async def mark_error(run_id: str, error: str) -> None:
    key = _key(run_id)
    await _client().hset(key, mapping={"status": "error", "error": error})
    await _client().hdel(key, "content")
    await _client().expire(key, RUN_TTL_SEC)
