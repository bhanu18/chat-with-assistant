"""Keep untrusted mail and its follow-ups out of unrelated model calls and exports."""
import re

from model.telegram_quotes import MAIL_OMITTED, QUOTE_HEADER, reply_parts, safe_quote

EMAIL = {"search_emails", "read_email_thread", "create_email_draft"}
PATTERN = (r"\b(?:gmail|e-?mails?|inbox|unread|mail|search_emails|read_email_thread|create_email_draft)\b"
           r"|\b(?:draft (?:a )?reply|draft .{0,100}@[\w.-]+|read (?:the )?thread from)\b"
           r"|อีเมล|เมล|กล่องจดหมาย")
_ORDINAL = (r"(?:(?:the )?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
            r"\d+(?:st|nd|rd|th)|last|latest|newest|oldest|earliest|next|previous)|the other)")
_NOUN = r"(?:one|message|thread)"
_NOUNS = r"(?:ones|messages|threads)"
_COUNT = r"(?:\d+|one|two|three|four|five|ten|a few|a couple of)"
_NUMBER = r"(?:number |no\. ?|#|(?:the )?(?:message|thread) #?)\d+"
_ITEM = (r"(?:it|that|this|them|these|those|"
         r"(?:all|both|each) of (?:them|these|those)|(?:them|these|those) (?:all|both)|"
         rf"(?:this|that|the) (?:(?:whole|full|entire|complete|original|same) )?{_NOUN}|"
         rf"(?:all (?:of )?)?(?:these|those|the) {_NOUNS}|"
         rf"{_ORDINAL}(?: {_NOUN})?|(?:the )?(?:first|last|latest|next) {_COUNT}(?: {_NOUNS})?|{_NUMBER})")

_LANGUAGE = (r"(?:(?:(?:simplified|traditional|mandarin|brazilian|american|british) )?"
             r"(?:thai|english|chinese|mandarin|cantonese|japanese|korean|vietnamese|indonesian|malay|"
             r"burmese|lao|khmer|filipino|tagalog|hindi|bengali|tamil|telugu|urdu|arabic|hebrew|persian|"
             r"turkish|russian|ukrainian|polish|czech|greek|german|dutch|swedish|norwegian|danish|finnish|"
             r"french|spanish|portuguese|italian|romanian|hungarian)|my (?:own |native |preferred )?language)")
# After "translate", any single word names the target language.
_TARGET = rf"(?:{_LANGUAGE}|(?:(?:simplified|traditional) )?[^\W\d_]+(?:-[^\W\d_]+)?)"
_MANNER = (r"(?:,? (?:for me|to me|again|once more|one more time|(?:right )?now|too|as well|"
           r"briefly|quickly|fully|completely|aloud|out loud|word for word|"
           r"in (?:brief|short|full|(?:more |greater )?detail|simple (?:terms|words|english))|"
           rf"(?:in|into|as|using) (?:{_COUNT} |a )?(?:(?:short|brief) )?"
           r"(?:sentences?|lines?|words?|paragraphs?|bullets?(?: points?)?|points?)|"
           rf"in {_LANGUAGE})){{0,3}}")

_VERB = (r"(?:(?:briefly|quickly) )?(?:re-?read|read(?: out| through| me)?|open(?: up)?|summari[sz]e|"
         r"recap|sum up|explain|show(?: me)?)")
_ACTION = (rf"{_VERB} {_ITEM}|sum {_ITEM} up|"
           rf"(?:give|show) me (?:a )?(?:(?:quick|brief|short) )?(?:summary|recap) of {_ITEM}|"
           rf"tell me (?:more )?about {_ITEM}|tell me what {_ITEM} says?|"
           rf"translate {_ITEM}(?: back)?(?: (?:for me|again))?(?: from {_TARGET})?"
           rf"(?: (?:back )?(?:to|into|in) {_TARGET})?")
_QUESTION = (rf"(?:(?:what|how) about )?{_ORDINAL} {_NOUN}|(?:what|how) about {_NUMBER}|"
             rf"who (?:sent|wrote) {_ITEM}|who(?: is|'s| was) the sender(?: of {_ITEM})?|"
             rf"who(?: is|'s| was| are| were) {_ITEM} from|who did {_ITEM} come from|"
             rf"what (?:does|do|did) {_ITEM} (?:say|mean)|what(?: is|'s| was| are| were) {_ITEM} about|"
             rf"when (?:was|were) {_ITEM} (?:sent|received)")
_REPLY = (r"(?:reply(?: back)?|respond|(?:draft|write|compose|prepare|create)(?: me)? (?:an? )?"
          r"(?:(?:quick|short|brief|polite|formal) )?(?:response|reply))"
          rf"(?: to (?:{_ITEM}|him|her|the sender))?(?: in {_LANGUAGE})?"
          r"(?: (?:saying|with|that|and say|to say) .+)?")

_THAI_ITEM = (r"(?: ?(?:มัน|อันนี้|อันนั้น|ทั้งหมด|(?:ข้อความ|ฉบับ|อัน)"
              r"(?:นี้|นั้น|แรก|ล่าสุด|ถัดไป|ก่อนหน้า|ที่ ?\d+)))?")
_THAI_LANGUAGE = (r"(?:กลับ)? ?(?:เป็น|ใน) ?(?:ภาษา)?"
                  r"(?:ไทย|อังกฤษ|จีน|ญี่ปุ่น|เกาหลี|เวียดนาม|ฝรั่งเศส|เยอรมัน|สเปน|รัสเซีย|ฮินดี)")
_THAI = (r"(?:ช่วย ?)?"
         rf"(?:(?:อ่าน|เปิด|สรุป|อธิบาย|ตอบกลับ|ร่างคำตอบ){_THAI_ITEM}"
         rf"(?: ?(?:อีกครั้ง|อีกรอบ|อีกที|สั้น ?ๆ|คร่าว ?ๆ|{_THAI_LANGUAGE}))?|"
         rf"แปล{_THAI_ITEM}(?: ?{_THAI_LANGUAGE})?)"
         r"(?: ?(?:ให้(?:หน่อย|ที|ด้วย)?|หน่อย|ด้วย))?(?: ?นะ)?(?: ?(?:ครับ|ค่ะ|คะ|จ้า))?")

_PLEASE = r"(?:please|pls|plz)"
# Match a complete reference, not individual words in a new question.
_FOLLOW = re.compile(
    r"(?:(?:ok|okay|alright|great|now|and|so|then|also|just)[,.!]? ){0,2}"
    rf"(?:(?:can|could|would|will) you )?(?:{_PLEASE},? )?(?:help me )?"
    rf"(?:(?:{_ACTION}|{_QUESTION}){_MANNER}|{_REPLY}|{_THAI})"
    rf"(?:,? (?:{_PLEASE}|thanks|thank you))?[.?!]*", re.I)


def _has_media(content):
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("type") in {"image", "image_url", "video", "video_url"}
        for block in content)


def _mail_request(text: str, previous: bool, media: bool = False) -> bool:
    quote, request = reply_parts(text)
    if re.search(PATTERN, request, re.I):
        return True
    # A caption such as "Translate this to Thai" refers to its own attachment.
    if media:
        return False
    # An explicit reply targets the quoted message, even if a different turn came last.
    refers_to_mail = safe_quote(quote) == MAIL_OMITTED if quote else previous
    if not refers_to_mail:
        return False
    words = request.split(maxsplit=15)
    return len(words) < 16 and bool(_FOLLOW.fullmatch(" ".join(words).replace("’", "'")))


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
                email = _mail_request(msg.text, previous, _has_media(msg.content))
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
