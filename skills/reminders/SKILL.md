---
name: reminders
description: Use when the user asks to be reminded, to list reminders, or to cancel one. Covers set_reminder, list_reminders, and cancel_reminder, including in_minutes and at_local.
---

# Reminders

- `set_reminder`, `list_reminders`, and `cancel_reminder` are one-shot reminders in this Telegram chat.
- When the user asks to be reminded, call `set_reminder`.
- Use `in_minutes` for a delay from now.
- Use `at_local` (`HH:MM` or `YYYY-MM-DD HH:MM`) for a clock time. In a private chat that clock is the user's timezone. Otherwise it is this PC's local time.
- Confirm the `due_local` value the tool returns.
- Do not tell the user to use their phone, a clock app, or a speaker.
