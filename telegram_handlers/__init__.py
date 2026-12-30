"""Telegram update handlers and their registration order."""

from telegram.ext import (
    Application, CallbackQueryHandler, CommandHandler, MessageHandler, MessageReactionHandler, filters,
)

from .commands import (start, help_cmd, users_cmd, allow_cmd, deny_cmd)
from .messages import (on_text, on_place, on_contact, on_edited, on_unsupported)
from .media import (on_photo, on_document, on_voice, on_audio, on_video, on_sticker)
from .reactions import (on_reaction)
from .gmail import gmail_command, gmail_callback


def register_handlers(app: Application) -> None:
    """Register commands and messages, with the unsupported fallback last."""
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("gmail", gmail_command))
    app.add_handler(CallbackQueryHandler(gmail_callback, pattern=r"^gmail:(save|cancel):[a-f0-9]{32}$"))
    app.add_handler(CommandHandler("users", users_cmd))
    app.add_handler(CommandHandler("allow", allow_cmd))
    app.add_handler(CommandHandler("deny", deny_cmd))
    app.add_handler(MessageHandler(filters.UpdateType.EDITED_MESSAGE, on_edited))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.VOICE, on_voice))
    app.add_handler(MessageHandler(filters.AUDIO, on_audio))
    app.add_handler(
        MessageHandler(filters.VIDEO | filters.VIDEO_NOTE | filters.ANIMATION, on_video)
    )
    app.add_handler(MessageHandler(filters.Sticker.ALL, on_sticker))
    app.add_handler(MessageHandler(filters.LOCATION | filters.VENUE, on_place))
    app.add_handler(MessageHandler(filters.CONTACT, on_contact))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(
        MessageHandler(
            filters.UpdateType.MESSAGE
            & ~filters.COMMAND
            & ~filters.StatusUpdate.ALL
            & ~filters.TEXT
            & ~filters.PHOTO
            & ~filters.Document.ALL
            & ~filters.VOICE
            & ~filters.AUDIO
            & ~filters.VIDEO
            & ~filters.VIDEO_NOTE
            & ~filters.ANIMATION
            & ~filters.Sticker.ALL
            & ~filters.LOCATION
            & ~filters.VENUE
            & ~filters.CONTACT,
            on_unsupported,
        )
    )
    app.add_handler(MessageReactionHandler(on_reaction))
