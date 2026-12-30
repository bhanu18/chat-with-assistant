"""Keep untrusted mail and its follow-ups out of unrelated model calls and exports."""
import re

from model.telegram_quotes import MAIL_OMITTED, QUOTE_HEADER, reply_parts, safe_quote

EMAIL = {"search_emails", "read_email_thread", "create_email_draft"}
PATTERN = (r"\b(?:gmail|e-?mails?|inbox|unread|mail|search_emails|read_email_thread|create_email_draft)\b"
           r"|\b(?:draft (?:a )?reply|draft .{0,100}@[\w.-]+|read (?:the )?thread from)\b"
           r"|อีเมล|เมล|กล่องจดหมาย")
_ORDINAL = r"(?:the )?(?:first|second|third|last|next|previous)"
_ITEM = (r"(?:it|that|them|those|this|(?:this|that|the) (?:message|thread|one)|"
         rf"{_ORDINAL}(?: one| message| thread)?|(?:number |#)\d+)")
# Match a complete reference, not individual words in a new question.
_FOLLOW = re.compile(
    r"(?:(?:can|could|would) you )?(?:please )?(?:"
    rf"(?:read|open|summari[sz]e|show(?: me)?|translate) {_ITEM}|"
    rf"(?:what about )?{_ORDINAL} (?:one|message|thread)|"
    rf"(?:reply|respond|draft (?:a )?(?:response|reply))(?: to {_ITEM})?(?: (?:saying|with|that) .+)?|"
    rf"who (?:sent {_ITEM}|is the sender|is {_ITEM} from)|what does {_ITEM} say|"
    r"(?:อ่าน|สรุป|ตอบกลับ|ร่างคำตอบ)(?:ฉบับ(?:นี้|นั้น|แรก|ถัดไป|ที่ ?\d+))?(?:ให้หน่อย)?"
    r")(?:,? please)?[.?!]*", re.I)


def _mail_request(text: str, previous: bool) -> bool:
    quote, request = reply_parts(text)
    if re.search(PATTERN, request, re.I):
        return True
    # An explicit reply targets the quoted message, even if a different turn came last.
    refers_to_mail = safe_quote(quote) == MAIL_OMITTED if quote else previous
    if not refers_to_mail:
        return False
    words = request.split(maxsplit=15)
    return len(words) < 16 and bool(_FOLLOW.fullmatch(" ".join(words)))


def _safe_block(block):
    """Older checkpoints can contain raw quotes from before bot-side redaction."""
    if isinstance(block, dict) and isinstance(block.get("text"), str):
        return {**block, "text": _safe_block(block["text"])}
    if not isinstance(block, str):
        return block
    text = block
    quote, _ = reply_parts(text)
    if not quote:
        return text
    return text.replace(QUOTE_HEADER + quote, QUOTE_HEADER + safe_quote(quote), 1)


def safe_history(messages):
    """Redact legacy quotes in inference copies without rewriting checkpoints."""
    result = []
    for msg in messages:
        if msg.type == "human" and QUOTE_HEADER in msg.text:
            raw = msg.content
            content = [_safe_block(b) for b in raw] if isinstance(raw, list) else _safe_block(raw)
            if content != raw:
                msg = msg.model_copy(update={"content": content})
        result.append(msg)
    return result


def split_history(messages):
    """Partition whole turns, including short references to the previous mail turn."""
    regular, mail = [], []
    current = []
    previous = False

    def finish():
        email = False
        for msg in current:
            if msg.type == "human":
                email = _mail_request(msg.text, previous)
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
    return safe_history(split_history(messages)[0])


def email_allowed(ctx):
    uid = getattr(ctx, "user_id", None)
    return (getattr(ctx, "private", False) and type(uid) is int and uid > 0
            and getattr(ctx, "chat_id", None) == uid)


def allowed_in_mail(name, args):
    if name in EMAIL | {"discover_tools", "retrieve_tool_result", "TelegramReply"}:
        return True
    return name == "read_file" and args.get("file_path") == "/skills/email/SKILL.md"
