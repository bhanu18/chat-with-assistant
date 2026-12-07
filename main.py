from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from telegram import Message, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, RetryAfter
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

load_dotenv()

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE = 4096
EDIT_MIN_INTERVAL_SEC = 0.45
PLACEHOLDER = "…"

# Runtime state filled by main()
CONFIG: dict[str, Any] = {}
OWNER_IDS: set[int] = set()
ALLOWED_USERS: set[int] = set()
ALLOWLIST_PATH: Path | None = None
HTTP: httpx.AsyncClient | None = None
BUSY_CHATS: set[int] = set()


class LlamaCppError(RuntimeError):
    pass


def split_ids(raw: str) -> set[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        ids.add(int(part))
    return ids


def load_config() -> dict[str, Any]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is required. Copy .env.example to .env and fill it in."
        )

    owners = split_ids(os.getenv("OWNER_TELEGRAM_IDS", ""))
    if not owners:
        raise SystemExit(
            "OWNER_TELEGRAM_IDS is required (comma-separated Telegram user IDs). "
            "Only owners can /allow and /deny users."
        )

    data_dir = Path(os.getenv("DATA_DIR", "./data")).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    return {
        "telegram_bot_token": token,
        "owner_ids": owners,
        "llama_cpp_base_url": os.getenv("LLAMA_CPP_BASE_URL", "http://127.0.0.1:8080").rstrip(
            "/"
        ),
        "llama_cpp_model": os.getenv("LLAMA_CPP_MODEL", "").strip(),
        "system_prompt": os.getenv(
            "SYSTEM_PROMPT",
            "You are a helpful assistant running locally via llama.cpp.",
        ).strip(),
        "temperature": float(os.getenv("LLAMA_CPP_TEMPERATURE", "0.7")),
        "max_tokens": int(os.getenv("LLAMA_CPP_MAX_TOKENS", "2048")),
        "data_dir": data_dir,
        "allowlist_path": data_dir / "allowed_users.json",
    }


def load_allowlist(path: Path) -> set[int]:
    if not path.exists():
        save_allowlist(path, set())
        return set()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(x) for x in raw.get("allowed_user_ids", [])}


def save_allowlist(path: Path, users: set[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"allowed_user_ids": sorted(users)}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def is_owner(user_id: int) -> bool:
    return user_id in OWNER_IDS


def is_allowed(user_id: int) -> bool:
    return user_id in OWNER_IDS or user_id in ALLOWED_USERS


def allow_user(user_id: int) -> bool:
    global ALLOWED_USERS
    if user_id in OWNER_IDS or user_id in ALLOWED_USERS:
        return False
    ALLOWED_USERS = set(ALLOWED_USERS)
    ALLOWED_USERS.add(user_id)
    assert ALLOWLIST_PATH is not None
    save_allowlist(ALLOWLIST_PATH, ALLOWED_USERS)
    return True


def deny_user(user_id: int) -> bool:
    global ALLOWED_USERS
    if user_id in OWNER_IDS or user_id not in ALLOWED_USERS:
        return False
    ALLOWED_USERS = set(ALLOWED_USERS)
    ALLOWED_USERS.discard(user_id)
    assert ALLOWLIST_PATH is not None
    save_allowlist(ALLOWLIST_PATH, ALLOWED_USERS)
    return True


def list_users() -> dict[str, list[int]]:
    return {
        "owners": sorted(OWNER_IDS),
        "allowed": sorted(ALLOWED_USERS),
    }


def truncate(text: str, limit: int = TELEGRAM_MAX_MESSAGE) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


async def stream_chat(user_text: str) -> AsyncIterator[str]:
    """Yield text deltas for a single-turn (stateless) llama.cpp completion."""
    assert HTTP is not None
    messages = [
        {"role": "system", "content": CONFIG["system_prompt"]},
        {"role": "user", "content": user_text},
    ]
    payload: dict[str, Any] = {
        "messages": messages,
        "stream": True,
        "temperature": CONFIG["temperature"],
        "max_tokens": CONFIG["max_tokens"],
    }
    if CONFIG["llama_cpp_model"]:
        payload["model"] = CONFIG["llama_cpp_model"]

    try:
        async with HTTP.stream(
            "POST",
            "/v1/chat/completions",
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", errors="replace")
                raise LlamaCppError(
                    f"llama.cpp returned HTTP {response.status_code}: {body[:500]}"
                )
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                text = delta.get("content")
                if text:
                    yield text
    except httpx.RequestError as exc:
        raise LlamaCppError(
            f"Cannot reach llama.cpp at {CONFIG['llama_cpp_base_url']}: {exc}"
        ) from exc


async def require_allowed(update: Update) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if is_allowed(user.id):
        return True
    if update.message:
        await update.message.reply_text(
            "You are not allowed to use this bot. Ask the owner to /allow your Telegram user id.\n"
            f"Your id: `{user.id}`",
            parse_mode=ParseMode.MARKDOWN,
        )
    return False


async def require_owner(update: Update) -> bool:
    user = update.effective_user
    if user is None:
        return False
    if is_owner(user.id):
        return True
    if update.message:
        await update.message.reply_text("Only the bot owner can run this command.")
    return False


async def safe_edit(message: Message, text: str) -> None:
    try:
        await message.edit_text(truncate(text))
    except RetryAfter as exc:
        await asyncio.sleep(exc.retry_after)
        await message.edit_text(truncate(text))
    except BadRequest as exc:
        if "not modified" not in str(exc).lower():
            logger.warning("edit_text failed: %s", exc)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    user = update.effective_user
    if user is None or update.message is None:
        return

    if not is_allowed(user.id):
        await update.message.reply_text(
            "This bot is private.\n"
            f"Your Telegram user id is `{user.id}`. Ask the owner to add you with /allow.",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    role = "owner" if is_owner(user.id) else "allowed user"
    await update.message.reply_text(
        f"Hi {user.first_name}. You are an {role}.\n\n"
        "Send any text and I will call your local llama.cpp model.\n"
        "Each message is independent (no chat memory).\n"
        "Replies stream into a single message.\n\n"
        "Commands: /help /users /allow /deny"
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if not await require_allowed(update):
        return
    assert update.message is not None
    await update.message.reply_text(
        "*Usage*\n"
        "• Send any text → streamed reply from llama.cpp (stateless)\n"
        "• /users — show owners and allowed users\n\n"
        "*Owner only*\n"
        "• `/allow <telegram_user_id>`\n"
        "• `/deny <telegram_user_id>`",
        parse_mode=ParseMode.MARKDOWN,
    )


async def users_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    del context
    if not await require_allowed(update):
        return
    assert update.message is not None
    listing = list_users()
    owners = ", ".join(str(i) for i in listing["owners"]) or "(none)"
    allowed = ", ".join(str(i) for i in listing["allowed"]) or "(none)"
    await update.message.reply_text(
        f"Owners: `{owners}`\nAllowed: `{allowed}`",
        parse_mode=ParseMode.MARKDOWN,
    )


async def allow_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_owner(update):
        return
    assert update.message is not None
    if not context.args:
        await update.message.reply_text("Usage: /allow <telegram_user_id>")
        return
    try:
        user_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("User id must be an integer.")
        return
    if allow_user(user_id):
        await update.message.reply_text(f"Allowed `{user_id}`.", parse_mode=ParseMode.MARKDOWN)
    else:
        await update.message.reply_text(
            f"`{user_id}` is already allowed (or is an owner).",
            parse_mode=ParseMode.MARKDOWN,
        )


async def deny_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_owner(update):
        return
    assert update.message is not None
    if not context.args:
        await update.message.reply_text("Usage: /deny <telegram_user_id>")
        return
    try:
        user_id = int(context.args[0])
    except ValueError:
        await update.message.reply_text("User id must be an integer.")
        return
    if is_owner(user_id):
        await update.message.reply_text(
            "Cannot deny an owner. Remove them from OWNER_TELEGRAM_IDS."
        )
        return
    if deny_user(user_id):
        await update.message.reply_text(f"Denied `{user_id}`.", parse_mode=ParseMode.MARKDOWN)
    else:
        await update.message.reply_text(
            f"`{user_id}` was not on the allowlist.",
            parse_mode=ParseMode.MARKDOWN,
        )


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    if update.message is None or update.effective_chat is None:
        return

    chat_id = update.effective_chat.id
    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    if chat_id in BUSY_CHATS:
        await update.message.reply_text(
            "Still generating the previous reply. Try again in a moment."
        )
        return

    BUSY_CHATS.add(chat_id)
    status = await update.message.reply_text(PLACEHOLDER)
    buffer = ""
    last_edit = 0.0
    last_sent = PLACEHOLDER

    try:
        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        async for delta in stream_chat(user_text):
            buffer += delta
            now = time.monotonic()
            if now - last_edit >= EDIT_MIN_INTERVAL_SEC and buffer != last_sent:
                await safe_edit(status, buffer)
                last_sent = buffer
                last_edit = now

        final = buffer.strip() or "(empty reply from model)"
        if final != last_sent:
            await safe_edit(status, final)
    except LlamaCppError as exc:
        logger.exception("llama.cpp error")
        await safe_edit(status, f"llama.cpp error:\n{exc}")
    except Exception as exc:  # noqa: BLE001
        logger.exception("unexpected error while streaming")
        await safe_edit(status, f"Bot error:\n{exc}")
    finally:
        BUSY_CHATS.discard(chat_id)


async def on_shutdown(application: Application) -> None:
    del application
    global HTTP
    if HTTP is not None:
        await HTTP.aclose()
        HTTP = None


def main() -> None:
    global CONFIG, OWNER_IDS, ALLOWED_USERS, ALLOWLIST_PATH, HTTP

    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        level=logging.INFO,
    )

    CONFIG = load_config()
    OWNER_IDS = set(CONFIG["owner_ids"])
    ALLOWLIST_PATH = CONFIG["allowlist_path"]
    ALLOWED_USERS = load_allowlist(ALLOWLIST_PATH)
    HTTP = httpx.AsyncClient(
        base_url=CONFIG["llama_cpp_base_url"],
        timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
    )

    app = (
        Application.builder()
        .token(CONFIG["telegram_bot_token"])
        .post_shutdown(on_shutdown)
        .build()
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("users", users_cmd))
    app.add_handler(CommandHandler("allow", allow_cmd))
    app.add_handler(CommandHandler("deny", deny_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    logger.info(
        "Starting bot → llama.cpp at %s (stateless streaming, function-based)",
        CONFIG["llama_cpp_base_url"],
    )
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
