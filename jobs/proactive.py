"""Redis state shared by the single scheduler and worker."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from jobs.store import QUEUE_KEY, _client

IDLE_KEY = "proactive:worker:idle"


async def note_activity(user_id: int, now: float):
    await _client().hset(f"proactive:user:{user_id}", "activity", str(now))


async def state_for(user_id: int):
    return await _client().hgetall(f"proactive:user:{user_id}")


async def worker_idle():
    redis = _client()
    return await redis.exists(IDLE_KEY) and not await redis.llen(QUEUE_KEY)


async def chat_waiting():
    return bool(await _client().llen(QUEUE_KEY))


def delivery_fields(state, decision, now):
    zone = decision["zone"]
    day = datetime.fromtimestamp(now, ZoneInfo(zone)).date().isoformat()
    count = int(state["count"]) if state.get("day") == day else 0
    recent = json.loads(state.get("recent", "[]"))
    recent.append([decision["topic"], decision["message"]])
    return {"sent": str(now), "zone": zone, "day": day, "count": str(count + 1),
            "recent": json.dumps(recent[-10:], ensure_ascii=False)}


async def record_delivery(user_id, state, decision, now):
    await _client().hset(f"proactive:user:{user_id}", mapping=delivery_fields(state, decision, now))
