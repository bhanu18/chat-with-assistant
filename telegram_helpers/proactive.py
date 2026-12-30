"""Schedule private suggestions and deliver only fresh worker decisions."""
import asyncio
import json
import logging
import random
import time

from jobs import cancel_run, submit_run, wait_for_run
from jobs.proactive import note_activity, record_delivery, state_for, worker_idle
from telegram_helpers import allowlist
from telegram_helpers.recent import remember
from telegram_helpers.replies import BUSY_CHATS

logger = logging.getLogger(__name__)


def permitted(uid, policy):
    return allowlist.is_owner(uid) or (not policy.owner_only and allowlist.is_allowed(uid))


async def track_activity(update, context):
    user, chat = update.effective_user, update.effective_chat
    if (user and chat and chat.type == "private" and chat.id == user.id
            and permitted(user.id, context.bot_data["proactive"])):
        try:
            await note_activity(user.id, time.time())
        except Exception as exc:
            logger.warning("Activity tracking failed (%s)", type(exc).__name__)


async def check_user(bot, uid, policy):
    if BUSY_CHATS or not permitted(uid, policy):
        return
    state = await state_for(uid)
    if (not policy.ready(state, time.time()) or random.random() >= policy.trigger_probability
            or not await worker_idle()):
        return
    run_id = await submit_run(uid, state["activity"], user_id=uid, private=True, job_type="proactive")
    try:
        result = await wait_for_run(run_id, 100)
    except (Exception, asyncio.CancelledError):
        await cancel_run(run_id)
        raise
    if result["status"] != "done" or not result["answer"]:
        logger.info("Proactive check finished without a suggestion")
        return
    decision = json.loads(result["answer"])
    current = await state_for(uid)
    if (BUSY_CHATS or not permitted(uid, policy) or current.get("activity") != state["activity"]
            or not policy.eligible(current, time.time(), decision["zone"])):
        return
    text = decision["message"]
    sent = await bot.send_message(chat_id=uid, text=text, disable_web_page_preview=True)
    await record_delivery(uid, current, decision, time.time())
    await submit_run(uid, {"message": text, "id": run_id}, user_id=uid, private=True,
                     job_type="delivered")
    remember(uid, sent.message_id, text)
    logger.info("Proactive suggestion delivered")


async def proactive_loop(application, policy):
    while True:
        await asyncio.sleep(policy.check_interval_minutes * 60)
        users = allowlist.OWNER_IDS if policy.owner_only else allowlist.OWNER_IDS | allowlist.ALLOWED_USERS
        for uid in sorted(users):
            try:
                await check_user(application.bot, uid, policy)
            except Exception as exc:
                logger.warning("Proactive check failed (%s)", type(exc).__name__)
