"""Plain-text rendering of the structured Telegram reply."""

from __future__ import annotations

import unittest

from agents.reply import Block, Line, TelegramReply, render_reply


class ReplyRenderTests(unittest.TestCase):
    def test_price_rows_keep_the_amount_on_the_next_line(self) -> None:
        reply = TelegramReply(
            blocks=[
                Block(
                    text=(
                        "Got it — noted your shoes as Unparallel Mocc. "
                        "Here's the full picture for a toe/forefoot-only resole in Bangkok:"
                    )
                ),
                Block(
                    heading="Recommendation: beta RESOLE (Bangkok)",
                    text="Will they take the UP Mocc? Send photos first.",
                ),
                Block(
                    text='Your case — toe/forefoot wear only = "half sole" service:',
                    lines=[
                        Line(
                            label="Half sole + rand, Stick rubber (Evolution/Plus/Super)",
                            value="฿1,500",
                        ),
                        Line(label="Half sole only, Stick rubber", value="฿1,300"),
                        Line(label="Half sole + rand, Vibram XS Grip2", value="฿1,700"),
                    ],
                    bullets=[
                        "Turnaround: 14 days standard, 7 days express (+฿300)",
                        "Payment: bank transfer (Krungthai)",
                    ],
                ),
                Block(
                    heading="Next step: send them photos. Here's a ready DM:",
                    text="Hi! I'd like to resole my Unparallel Mocc.",
                ),
            ]
        )
        shown = render_reply(reply)
        self.assertIn("Recommendation: beta RESOLE (Bangkok)", shown)
        self.assertNotIn("##", shown)
        self.assertNotIn("|", shown)
        self.assertIn(
            "• Half sole + rand, Stick rubber (Evolution/Plus/Super)\n  ฿1,500",
            shown,
        )
        self.assertIn("• Half sole only, Stick rubber\n  ฿1,300", shown)
        self.assertIn("• Half sole + rand, Vibram XS Grip2\n  ฿1,700", shown)
        self.assertIn("• Turnaround: 14 days standard, 7 days express (+฿300)", shown)
        self.assertIn("Hi! I'd like to resole my Unparallel Mocc.", shown)

    def test_shop_card_uses_one_block(self) -> None:
        reply = TelegramReply(
            blocks=[
                Block(
                    heading="Beta RESOLE (Bangkok)",
                    lines=[
                        Line(label="Price", value="1,300–1,900"),
                        Line(label="Turnaround", value="14 days"),
                    ],
                )
            ]
        )
        shown = render_reply(reply)
        self.assertEqual(
            shown,
            "Beta RESOLE (Bangkok)\n\n• Price\n  1,300–1,900\n• Turnaround\n  14 days",
        )


if __name__ == "__main__":
    unittest.main()
