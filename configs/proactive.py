"""Opt-in scheduling policy for private Telegram suggestions."""
import os
from datetime import datetime, time
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field


class ProactiveConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool = False
    owner_only: bool = True
    check_interval_minutes: int = Field(30, ge=1)
    trigger_probability: float = Field(.15, ge=0, le=1)
    min_inactivity_minutes: int = Field(120, ge=0)
    cooldown_hours: float = Field(6, ge=0, allow_inf_nan=False)
    max_messages_per_day: int = Field(2, ge=1)
    active_start: time = time(9)
    active_end: time = time(22)
    max_tokens: int = Field(512, ge=1, le=2048)

    @classmethod
    def from_env(cls):
        return cls(**{key: os.environ[name] for key in cls.model_fields
                      if (name := "PROACTIVE_" + key.upper()) in os.environ})

    def ready(self, state: dict, now: float) -> bool:
        if not self.enabled or not state.get("activity"):
            return False
        activity = float(state["activity"])
        sent = float(state.get("sent", 0))
        # Give an unanswered suggestion twice the normal cooldown.
        cooldown = self.cooldown_hours * 3600 * (2 if sent > activity else 1)
        return now - activity >= self.min_inactivity_minutes * 60 and (not sent or now - sent >= cooldown)

    def eligible(self, state: dict, now: float, zone: str) -> bool:
        if not self.ready(state, now):
            return False
        local = datetime.fromtimestamp(now, ZoneInfo(zone or state.get("zone", "Asia/Bangkok")))
        start, end = self.active_start, self.active_end
        clock = local.time()
        if start < end and not start <= clock < end:
            return False
        if start > end and end <= clock < start:
            return False
        return state.get("day") != local.date().isoformat() or int(state["count"]) < self.max_messages_per_day
