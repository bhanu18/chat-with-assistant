"""Environment and limits for the Telegram bot."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]

TELEGRAM_MAX_MESSAGE = 4096
MAX_UPLOAD_BYTES = 1_000_000
MAX_IMAGE_BYTES = 8_000_000
MAX_PDF_BYTES = 15_000_000
MAX_VIDEO_BYTES = 20_000_000
MAX_VIDEO_SECONDS = 60
MAX_FILE_CHARS = 48_000
MAX_VOICE_BYTES = 8_000_000
MAX_VOICE_SECONDS = 180
MAX_PREDICTION_ROUNDS = 16
GENERATION_TIMEOUT_SEC = 1800
REMINDER_POLL_SEC = 5
_API_TOKEN_RE = re.compile(
    r"^sk-lm-(?P<client_id>[A-Za-z0-9]{8}):(?P<client_key>[A-Za-z0-9]{20})$"
)
TEXT_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".log",
        ".csv",
        ".tsv",
        ".json",
        ".jsonl",
        ".xml",
        ".html",
        ".htm",
        ".css",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".py",
        ".rb",
        ".go",
        ".rs",
        ".java",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cs",
        ".php",
        ".sh",
        ".bash",
        ".ps1",
        ".sql",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".env",
        ".tex",
        ".lua",
        ".swift",
        ".kt",
    }
)
TEXT_MIME_TYPES = frozenset(
    {
        "application/json",
        "application/xml",
        "application/javascript",
        "application/x-yaml",
        "application/yaml",
        "application/toml",
    }
)


def split_ids(raw: str) -> set[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        ids.add(int(part))
    return ids


def first_owner_id(raw: str) -> int | None:
    """First id in OWNER_TELEGRAM_IDS, in the order written.

    split_ids() returns a set, so it cannot choose this id.
    """
    for part in raw.split(","):
        part = part.strip()
        if part:
            return int(part)
    return None


def openai_base_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise SystemExit(
            "LLAMA_CPP_BASE_URL must be an http URL such as http://127.0.0.1:1234."
        )
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    return url


def load_config() -> dict[str, Any]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is required. Copy .env.example to .env and fill it in."
        )

    raw_owners = os.getenv("OWNER_TELEGRAM_IDS", "")
    owners = split_ids(raw_owners)
    if not owners:
        raise SystemExit(
            "OWNER_TELEGRAM_IDS is required (comma-separated Telegram user IDs). "
        )
    owner_id = first_owner_id(raw_owners)
    if owner_id is None:
        raise SystemExit(
            "OWNER_TELEGRAM_IDS is required (comma-separated Telegram user IDs). "
        )

    data_dir = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    base_url = os.getenv("LLAMA_CPP_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        raise SystemExit(
            "LLAMA_CPP_BASE_URL is required "
            "(OpenAI-compatible server, for example http://127.0.0.1:1234)."
        )

    model = os.getenv("LLAMA_CPP_MODEL", "").strip()
    if not model:
        raise SystemExit("LLAMA_CPP_MODEL is required.")

    prompt_file = os.getenv("SYSTEM_PROMPT_FILE", "").strip()
    inline_prompt = os.getenv("SYSTEM_PROMPT", "").strip()
    if prompt_file:
        prompt_path = Path(prompt_file).expanduser()
        if not prompt_path.is_absolute():
            prompt_path = ROOT / prompt_path
        if not prompt_path.is_file():
            raise SystemExit(f"SYSTEM_PROMPT_FILE does not exist: {prompt_path}")
        system_prompt = prompt_path.read_text(encoding="utf-8").strip()
    elif inline_prompt:
        system_prompt = inline_prompt
    else:
        raise SystemExit("SYSTEM_PROMPT_FILE or SYSTEM_PROMPT is required.")

    lm_api_token = os.getenv("LM_API_TOKEN", "").strip()
    if not lm_api_token:
        raise SystemExit(
            "LM_API_TOKEN is required. Paste the token LM Studio showed "
            "when you created telegram-assistant."
        )
    # if _API_TOKEN_RE.fullmatch(lm_api_token) is None:
    #     raise SystemExit(
    #         "LM_API_TOKEN must be the sk-lm- token LM Studio showed once."
    #     )

    redis_url = os.getenv("REDIS_URL", "").strip()
    if not redis_url.startswith(("redis://", "rediss://")):
        raise SystemExit(
            "REDIS_URL must be a redis URI, for example redis://127.0.0.1:6379/0."
        )

    context_tokens = int(os.getenv("LLAMA_CPP_CONTEXT_TOKENS", "32768"))
    if context_tokens < 4096:
        raise SystemExit("LLAMA_CPP_CONTEXT_TOKENS must be at least 4096.")

    from configs.context import ContextConfig
    from configs.proactive import ProactiveConfig
    try:
        context_config = ContextConfig.from_env()
    except ValueError as exc:
        raise SystemExit(f"Invalid context configuration: {exc}") from exc

    return {
        "proactive": ProactiveConfig.from_env(),
        "telegram_bot_token": token,
        "owner_ids": owners,
        "owner_id": owner_id,
        "llama_cpp_base_url": base_url,
        "openai_base_url": openai_base_url(base_url),
        "llama_cpp_model": model,
        "system_prompt": system_prompt,
        "lm_api_token": lm_api_token,
        "whisper_model": os.getenv("WHISPER_MODEL", "base").strip() or "base",
        "temperature": float(os.getenv("LLAMA_CPP_TEMPERATURE", "0.7")),
        "max_tokens": context_config.profiles["general"].max_tokens,
        "context_config": context_config,
        "context_tokens": context_tokens,
        "data_dir": data_dir,
        "allowlist_path": data_dir / "allowed_users.json",
        "redis_url": redis_url,
    }
