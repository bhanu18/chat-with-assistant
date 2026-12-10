from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes

from telegram_helpers import added_emojis, recall
from telegram_helpers.allowlist import require_allowed
from telegram_helpers.replies import stream_reply


async def on_reaction(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await require_allowed(update):
        return
    reaction = update.message_reaction
    if reaction is None:
        return
    added = added_emojis(reaction.old_reaction, reaction.new_reaction)
    if not added:
        return
    chat_id = reaction.chat.id
    remembered = recall(chat_id, reaction.message_id)
    if remembered is None:
        await context.bot.send_message(
            chat_id=chat_id,
            text="I saw that reaction, but that message is no longer in this session.",
            reply_to_message_id=reaction.message_id,
        )
        return
    emoji = ", ".join(added)
    await stream_reply(
        update,
        context,
        (
            f"The user reacted with {emoji} to this message:\n"
            f"---\n{remembered}\n---"
        ),
        reply_to_message_id=reaction.message_id,
    )
