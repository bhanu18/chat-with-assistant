from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _split_ids(raw: str) -> set[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        ids.add(int(part))
    return ids


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    owner_ids: set[int]
    llama_cpp_base_url: str
    llama_cpp_model: str
    system_prompt: str
    temperature: float
    max_tokens: int
    data_dir: Path


def load_settings() -> Settings:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is required. Copy .env.example to .env and fill it in.")

    owners = _split_ids(os.getenv("OWNER_TELEGRAM_IDS", ""))
    if not owners:
        raise SystemExit(
            "OWNER_TELEGRAM_IDS is required (comma-separated Telegram user IDs). "
            "Only owners can /allow and /deny users."
        )

    data_dir = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        telegram_bot_token=token,
        owner_ids=owners,
        llama_cpp_base_url=os.getenv("LLAMA_CPP_BASE_URL", "http://127.0.0.1:8080").rstrip("/"),
        llama_cpp_model=os.getenv("LLAMA_CPP_MODEL", "").strip(),
        system_prompt=os.getenv(
            "SYSTEM_PROMPT",
            "You are a helpful assistant running locally via llama.cpp.",
        ).strip(),
        temperature=float(os.getenv("LLAMA_CPP_TEMPERATURE", "0.7")),
        max_tokens=int(os.getenv("LLAMA_CPP_MAX_TOKENS", "2048")),
        data_dir=data_dir,
    )
