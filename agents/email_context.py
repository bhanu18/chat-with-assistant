"""Keep untrusted mail and its follow-ups out of unrelated model calls and exports."""
import re

EMAIL = {"search_emails", "read_email_thread", "create_email_draft"}
PATTERN = (r"\b(?:gmail|e-?mails?|inbox|unread|mail|search_emails|read_email_thread|create_email_draft)\b"
           r"|\b(?:draft (?:a )?reply|draft .{0,100}@[\w.-]+|read (?:the )?thread from)\b"
           r"|อีเมล|เมล|กล่องจดหมาย")
_FOLLOW = re.compile(r"\b(?:it|that|them|those|thread|reply|respond|draft|first|second|third|next|"
                     r"summarize|read|sender|last one)\b|ตอบกลับ|ฉบับ|ร่าง", re.I)


def split_history(messages):
    """Partition whole turns, including short references to the previous mail turn."""
    regular, mail = [], []
    current = []
    previous = False

    def finish():
        email = False
        for msg in current:
            if msg.type == "human":
                text = msg.text
                email = bool(re.search(PATTERN, text, re.I) or
                             (previous and len(text.split()) < 16 and _FOLLOW.search(text)))
            if (getattr(msg, "name", None) in EMAIL or
                    any(call["name"] in EMAIL for call in getattr(msg, "tool_calls", []))):
                email = True
        (mail if email else regular).extend(current)
        return email

    for msg in messages:
        if msg.type == "human" and current:
            previous = finish()
            current = []
        current.append(msg)
    is_mail = finish()
    return regular, mail, is_mail


def ordinary(messages):
    return split_history(messages)[0]


def email_allowed(ctx):
    uid = getattr(ctx, "user_id", None)
    return (getattr(ctx, "private", False) and type(uid) is int and uid > 0
            and getattr(ctx, "chat_id", None) == uid)


def allowed_in_mail(name, args):
    if name in EMAIL | {"discover_tools", "retrieve_tool_result", "TelegramReply"}:
        return True
    return name == "read_file" and args.get("file_path") == "/skills/email/SKILL.md"
