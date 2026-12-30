"""Telegram reply framing shared by the bot and the worker."""

SIGN_IN_LABEL = "Sign-in code:"
GMAIL_PREFIX = "Gmail\n"
QUOTE_HEADER = "The user is replying to this message:\n---\n"
QUOTE_END = "\n---"
MAIL_OMITTED = "[Gmail message omitted]"


def safe_quote(body: str) -> str:
    """Keep codes and private mail out of the text attached to a new request."""
    if body.startswith("Telegram user ") and (SIGN_IN_LABEL in body or "Pairing code:" in body):
        return "[Gmail pairing code omitted]"
    if body.startswith((GMAIL_PREFIX, "Gmail draft preview\n", "Gmail draft continued\n")):
        return MAIL_OMITTED
    return body


def reply_parts(text: str) -> tuple[str, str]:
    """Return the quoted text and the user's request, skipping edit/forward notes."""
    prefix, header, rest = text.partition(QUOTE_HEADER)
    if not header or (prefix and not prefix.startswith(
            ("The user edited their message.", "This message was forwarded from "))):
        return "", text
    quote, end, request = rest.rpartition(QUOTE_END + "\n\n")
    if not end:
        return rest.removesuffix(QUOTE_END), ""
    return quote, request
