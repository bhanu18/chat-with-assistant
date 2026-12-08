"""The structured reply the model returns, and the plain text Telegram shows."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Line(BaseModel):
    """One labeled fact, such as a price. Plain text only."""

    label: str = Field(description="What this line is. No markdown.")
    value: str = Field(description="The fact, such as a price. No markdown.")


class Block(BaseModel):
    """One section of the Telegram message, in reading order."""

    heading: str = Field(
        default="",
        description="Short title. Empty when this block continues the previous one. No markdown.",
    )
    text: str = Field(
        default="",
        description="Prose sentences. No markdown and no pipe tables.",
    )
    lines: list[Line] = Field(
        default_factory=list,
        description="Labeled rows such as a price list. Empty when there are none.",
    )
    bullets: list[str] = Field(
        default_factory=list,
        description="Short points. No markdown.",
    )


class TelegramReply(BaseModel):
    """The user-visible Telegram answer.

    Call this only after lookups are finished. Do not also write the answer
    as a normal chat message. Put a comparison or a price list in lines.
    """

    blocks: list[Block] = Field(
        description="The reply in order. Use a block with lines for any comparison or price list.",
    )


def checkpoint_serializer() -> Any:
    """Checkpoint serializer that can reload a TelegramReply stored on the chat thread."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return JsonPlusSerializer(allowed_msgpack_modules=[Line, Block, TelegramReply])


def render_reply(reply: TelegramReply) -> str:
    """Turn the schema into the message Telegram displays.

    A labeled row keeps the value on the next indented line, so a long option
    name can wrap without pulling the price into the middle of the sentence.
    """
    parts = [_block_text(block) for block in reply.blocks]
    parts = [part for part in parts if part]
    return "\n\n".join(parts).strip()


def _block_text(block: Block) -> str:
    parts: list[str] = []
    heading = block.heading.strip()
    text = block.text.strip()
    if heading:
        parts.append(heading)
    if text:
        parts.append(text)
    rows = [_row_text(line) for line in block.lines]
    rows = [row for row in rows if row]
    if rows:
        parts.append("\n".join(rows))
    bullets = [f"• {item.strip()}" for item in block.bullets if item.strip()]
    if bullets:
        parts.append("\n".join(bullets))
    return "\n\n".join(parts)


def _row_text(line: Line) -> str:
    label = line.label.strip()
    value = line.value.strip()
    if label and value:
        return f"• {label}\n  {value}"
    if label or value:
        return f"• {label or value}"
    return ""
