"""Deliver due reminders through the Telegram bot."""

from __future__ import annotations

import asyncio
import logging

from telegram.ext import Application

from configs import REMINDER_POLL_SEC
from tools.reminders import mark_reminder_sent, pending_due

logger = logging.getLogger(__name__)


async def dispatch_due_reminders(application: Application) -> None:
    for row in pending_due():
        reminder_id = str(row.get("id") or "")
        chat_id = row.get("chat_id")
        text = str(row.get("text") or "").strip()
        if not reminder_id or not isinstance(chat_id, int) or not text:
            continue
        try:
            await application.bot.send_message(chat_id=chat_id, text=f"Reminder: {text}")
        except Exception:
            logger.exception("failed to send reminder %s", reminder_id)
            continue
        mark_reminder_sent(reminder_id)


async def reminder_loop(application: Application) -> None:
    while True:
        try:
            await dispatch_due_reminders(application)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("reminder dispatch failed")
        await asyncio.sleep(REMINDER_POLL_SEC)
