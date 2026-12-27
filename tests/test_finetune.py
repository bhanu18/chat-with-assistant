"""Use disposable LangGraph databases. No Telegram, Redis or inference required."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite import SqliteSaver

from agents.reply import checkpoint_serializer
from frontend.server import create_app, launch
from scripts.finetune.__main__ import main as cli
from scripts.finetune.exporter import Exporter, ReviewError
from scripts.finetune.history import TRUNCATION_MARKER, recent_pairs, recent_trajectories


def pair(question="What is a haiku?", answer="A short poem."):
    return [HumanMessage(question), AIMessage(answer)]


def structured():
    args = {"blocks": [{"text": "สวัสดี", "lines": [{"label": "Tea", "value": "30 THB"}]}]}
    return [
        AIMessage("private draft", tool_calls=[{"name": "lookup", "args": {}, "id": "one"}]),
        ToolMessage("private result", name="lookup", tool_call_id="one"),
        AIMessage("", additional_kwargs={"reasoning_content": "private reasoning"},
                  tool_calls=[{"name": "TelegramReply", "args": args, "id": "two"}]),
        ToolMessage("private payload", name="TelegramReply", tool_call_id="two"),
    ]


class HistoryTests(unittest.TestCase):
    def test_text_blocks_exclude_reasoning_and_incomplete_replies(self):
        reasoning = {"type": "reasoning", "reasoning": "private reasoning"}
        blocks = [reasoning, {"type": "text", "text": " Light "}, {"type": "text", "text": "blue. "}]
        history = [
            HumanMessage("What color?"), AIMessage(blocks),
            HumanMessage("No visible answer"), AIMessage([reasoning]),
            HumanMessage("Cut off"), AIMessage(blocks, response_metadata={"finish_reason": "length"}),
        ]
        self.assertEqual(recent_pairs(history, 20), [("What color?", "Light blue.")])

    def test_only_the_final_answer_in_each_turn(self):
        history = [
            SystemMessage("internal"), AIMessage("orphan"), HumanMessage("abandoned"),
            HumanMessage("unfinished"), *structured()[:2],
            HumanMessage("plain"), *structured()[:2], AIMessage("visible"),
            HumanMessage("structured"), *structured(),
            HumanMessage("cut off"), AIMessage("partial", response_metadata={"finish_reason": "length"}),
            HumanMessage("pending"),
        ]
        self.assertEqual(recent_pairs(history, 20), [
            ("plain", "visible"), ("structured", "สวัสดี\n\n• Tea\n  30 THB")])
        self.assertEqual(recent_pairs(history, 2), [])

    def test_no_unconfirmed_tools_summaries_media_or_wrapped_prompts(self):
        broken = structured()
        broken[-1].tool_call_id = "unrelated"
        failed = structured()
        failed[-1].status = "error"
        malformed = structured()
        malformed[-2].tool_calls[0]["args"] = {"blocks": 1}
        history = [
            HumanMessage("invalid"), *malformed,
            HumanMessage("mismatch"), *broken,
            HumanMessage("error"), *failed,
            HumanMessage("pending"), *structured()[:-1],
            HumanMessage("summary", additional_kwargs={"lc_source": "summarization"}), AIMessage("yes"),
            HumanMessage([{"type": "image_url", "image_url": {"url": "omitted"}}]), AIMessage("photo"),
            *pair("The user shared a contact: Someone"),
            *pair("The user is replying to this message:\nquote"),
            *pair("This message was forwarded from Someone."),
            *pair("Review this\n\n--- file: test ---\nbody"),
            *pair("The user sent a voice note. This is the transcript:\n\nhello"),
            *pair("/allow"),
        ]
        self.assertEqual(recent_pairs(history, 100), [])


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = self.folder / "checkpoints.sqlite"
        self.output = self.folder / "fine-tuning"

    def seed(self, thread, history, namespace=""):
        with SqliteSaver.from_conn_string(str(self.db)) as saver:
            saver.serde = checkpoint_serializer()
            checkpoint = empty_checkpoint()
            checkpoint["channel_values"]["messages"] = history
            return saver.put({"configurable": {"thread_id": thread, "checkpoint_ns": namespace}},
                             checkpoint, {}, {})

    def test_only_duplicate_masked_labels_get_account_prefixes(self):
        for thread in ("123456", "223456", "337890"):
            self.seed(thread, pair())
        exporter = Exporter(self.folder)
        first, second, third = exporter.accounts
        self.assertEqual(exporter.labels(), {
            first: f"Private chat •••• 3456 ({first[:4]})",
            second: f"Private chat •••• 3456 ({second[:4]})",
            third: "Private chat •••• 7890",
        })

    def test_matching_prefixes_expand_until_labels_are_distinct(self):
        self.seed("123456", pair())
        self.seed("223456", pair())
        with patch("scripts.finetune.exporter._digest", side_effect=["abcd1", "abcd2"]):
            exporter = Exporter(self.folder)
        self.assertEqual(list(exporter.labels().values()), [
            "Private chat •••• 3456 (abcd1)", "Private chat •••• 3456 (abcd2)",
        ])

    def test_delta_replay_uses_snapshot_and_committed_writes_only(self):
        config = self.seed("10001", [HumanMessage("old", id="q"), AIMessage("old answer", id="a")])
        with SqliteSaver.from_conn_string(str(self.db)) as saver:
            saver.serde = checkpoint_serializer()
            saver.put_writes(config, [("messages", [RemoveMessage(id="q"), RemoveMessage(id="a"),
                                                     HumanMessage("new"), *structured()])], "node")
            latest = saver.put(config, empty_checkpoint(), {}, {})
            saver.put_writes(latest, [("messages", pair("pending"))], "pending")
        before = self.db.read_bytes()
        exporter = Exporter(self.folder)
        account, = exporter.labels()
        result = exporter.review(account)
        line, = result["recent"].values()
        self.assertEqual(json.loads(line), {"messages": [
            {"role": "user", "content": "new"},
            {"role": "assistant", "content": "สวัสดี\n\n• Tea\n  30 THB"},
        ]})
        self.assertEqual(before, self.db.read_bytes())
        self.assertFalse(self.output.exists())

    def test_opt_in_is_account_scoped_deduplicated_and_reversible(self):
        self.seed("-10001", pair("group"))
        self.seed("10001", pair("hidden"), "child")
        self.seed("other", pair())
        self.seed("10001", pair() + pair() + pair("other question"))
        self.seed("10002", pair())
        exporter = Exporter(self.folder)
        first, second = exporter.labels()
        self.assertNotIn("10001", json.dumps(exporter.labels()))
        preview = exporter.review(first)
        self.assertEqual(len(preview["recent"]), 2)
        key = next(iter(preview["recent"]))
        for account, keys in ((second, [key]), (first, []), (first, [key, "bad"]), ("../outside", [key])):
            with self.assertRaises(ReviewError):
                exporter.review(account, "export", keys)
        self.assertFalse(self.output.exists())

        saved = exporter.review(first, "export", [key, key])
        path = self.folder / saved["file"]
        self.assertNotIn("10001", str(path.name))
        exporter.review(first, "export", [key])
        self.assertEqual(path.read_bytes(), (preview["recent"][key] + "\n").encode())
        self.assertEqual(exporter.review(second)["saved"], {})
        self.assertEqual(len(Exporter(self.folder).review(first)["saved"]), 1)
        self.assertEqual(exporter.review(first, "remove", [key])["saved"], {})
        self.assertEqual(path.read_bytes(), b"")
        self.assertEqual(exporter.review(first), preview)

    def test_filter_both_roles_and_reject_stale_approval(self):
        risky = ["person@example.test", "@handle", "t.me/person", "My name is Test",
                 "CHAT_ID: 42", "123456:abcdef", "sk-proj-abcdefgh", "Bearer abc",
                 "password=abcd", "exact-value", "call +1 (234) 567-8901", "a%40b.co",
                 "<think>hidden</think>", "https://example.test/path", "user_id=abc",
                 "I'm Alice", "123 Cherry Street", "CUSTOM_TOKEN=abc", "Your name is Bob"]
        turns = [message for text in risky for message in pair(text) + pair("ok", text)]
        self.seed("10001", turns + pair())
        with patch.dict(os.environ, {"LM_API_TOKEN": "exact-value"}):
            exporter = Exporter(self.folder, 100)
        account, = exporter.labels()
        key, = exporter.review(account)["recent"]
        self.seed("10001", pair("edited"))
        with self.assertRaises(ReviewError):
            exporter.review(account, "export", [key])
        self.assertFalse(self.output.exists())

    @patch("scripts.finetune.exporter.dotenv_values", return_value={
        "LM_API_TOKEN": "  example-file-value  ", "LANGSMITH_API_KEY": "  example-tracing-value  ",
        "UNUSED_SECRET": "   ",
    })
    @patch.dict(os.environ, {"LM_API_TOKEN": "\texample-override-value ", "TELEGRAM_BOT_TOKEN": " example-bot-value "},
                clear=True)
    def test_protects_trimmed_credentials_from_both_sources(self, _dotenv):
        self.seed("10001", pair("Show example-override-value") + pair("Check", "example-file-value")
                  + pair("example-bot-value") + pair("Check", "example-tracing-value") + pair())
        exporter = Exporter(self.folder)
        account, = exporter.labels()
        recent = exporter.review(account)["recent"]
        self.assertEqual(len(recent), 1)
        result = exporter.review(account, "export", list(recent))
        record = json.loads((self.folder / result["file"]).read_text(encoding="utf-8"))
        self.assertEqual(record["messages"][0]["content"], "What is a haiku?")

    @patch("scripts.finetune.exporter.dotenv_values", return_value={})
    @patch.dict(os.environ, {}, clear=True)
    def test_tokenizer_settings_and_budgets_do_not_block_saved_examples(self, _dotenv):
        self.seed("10001", pair("How does an automatic door work?") + pair("What is 4096 squared?"))
        exporter = Exporter(self.folder)
        account, = exporter.labels()
        first, second = exporter.review(account)["recent"]
        exporter.review(account, "export", [first])
        with patch.dict(os.environ, {"CONTEXT_TOKENIZER_MODE": "auto", "LLAMA_CPP_MAX_TOKENS": "4096"}):
            reopened = Exporter(self.folder)
        preview = reopened.review(account)
        self.assertIn(first, preview["saved"])
        self.assertIn(second, preview["recent"])
        self.assertEqual(len(reopened.review(account, "export", [second])["saved"]), 2)
        self.assertFalse(reopened.review(account, "remove", [first, second])["saved"])

    def test_recent_pairs_are_ordered_by_last_occurrence(self):
        self.seed("10001", pair("Repeated question") + pair("Middle question") + pair("Repeated question"))
        exporter = Exporter(self.folder)
        account, = exporter.labels()
        # The frontend displays the chronological API response in reverse.
        newest_first = reversed(exporter.review(account)["recent"].values())
        self.assertEqual([json.loads(line)["messages"][0]["content"] for line in newest_first],
                         ["Repeated question", "Middle question"])

    def test_refuses_to_overwrite_malformed_file(self):
        self.seed("10001", pair())
        exporter = Exporter(self.folder)
        account, = exporter.labels()
        data = exporter.review(account)
        self.output.mkdir()
        path = self.folder / data["file"]
        path.write_bytes(b'{"unexpected":42}\n')
        with self.assertRaises(ReviewError):
            exporter.review(account, "export", list(data["recent"]))
        self.assertEqual(path.read_bytes(), b'{"unexpected":42}\n')

    def test_missing_checkpoint_never_creates_a_database(self):
        with self.assertRaises(ReviewError):
            Exporter(self.folder)
        self.assertFalse(self.db.exists())

    def test_cli_lists_previews_and_exports_only_selected_keys(self):
        self.seed("10001", pair("Older") + pair("Private", "person@example.test")
                  + pair("First") + pair("Latest", "Two\nlines"))

        def invoke(*args):
            with patch.dict(os.environ, {"DATA_DIR": str(self.folder)}), redirect_stdout(StringIO()) as output:
                cli(list(args))
            return output.getvalue()

        listing = invoke("--list")
        self.assertNotIn("10001", listing)
        account = listing.split()[0]
        options = ("--account", account, "--limit", "3")
        preview = invoke(*options)
        self.assertNotIn("Older", preview)
        self.assertNotIn("example.test", preview)
        first, second, summary = preview.splitlines()
        self.assertIn("Latest", first)
        self.assertIn("First", second)
        self.assertIn("2 available", summary)
        self.assertFalse(self.output.exists())
        key, line = first.split(" ", 1)
        self.assertIn("1 saved", invoke(*options, "--export", key))
        saved = (self.output / f"{account}.jsonl").read_text(encoding="utf-8")
        self.assertEqual(json.loads(saved), json.loads(line))

    def test_cli_help_and_invalid_export_do_not_start_ui_or_read_chats(self):
        with (patch("frontend.server.launch") as launch_ui,
              patch("scripts.finetune.exporter.Exporter") as exporter,
              redirect_stdout(StringIO()) as output, redirect_stderr(StringIO())):
            cli([])
            self.assertIn("--list", output.getvalue())
            with self.assertRaises(SystemExit) as error:
                cli(["--export", "example"])
            self.assertEqual(error.exception.code, 2)
            launch_ui.assert_not_called()
            exporter.assert_not_called()

    def frontend_client(self):
        host = "127.0.0.1:8765"
        app = create_app(self.folder, host=host, session="synthetic-session")
        return TestClient(app, base_url="http://" + host,
                          headers={"Origin": "http://" + host, "X-Session": "synthetic-session"})

    def test_ui_starts_without_checkpoints_and_only_serves_public_assets(self):
        frontend = Path(__file__).resolve().parents[1] / "frontend"
        with self.frontend_client() as client:
            for url, name in (("/", "index.html"), ("/app.js", "app.js"), ("/style.css", "style.css")):
                response = client.get(url, headers={"X-Session": "", "Origin": ""})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, (frontend / name).read_bytes())
                self.assertEqual(response.headers["Cache-Control"], "no-store")
            for url in ("/server.py", "/api/finetune.py", "/.env", "/docs", "/openapi.json"):
                self.assertEqual(client.get(url).status_code, 404)
            response = client.post("/api/finetune", json={"action": "accounts"})
            self.assertEqual(response.status_code, 400)
            self.assertIn("checkpoints.sqlite", response.json()["error"])
        self.assertFalse(self.db.exists())

    def test_ui_requires_local_origin_and_session(self):
        self.seed("10001", pair())
        with self.frontend_client() as client:
            for headers in ({"Origin": "https://other.test"}, {"X-Session": "wrong"}, {"Host": "other.test"}):
                response = client.post("/api/finetune", json={"action": "accounts"}, headers=headers)
                self.assertEqual(response.status_code, 403)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
            for payload in ({"action": "private-input"}, {"action": "preview", "account": ["private-input"]},
                            {"action": "accounts", "unused": "private-input" * 3000}):
                response = client.post("/api/finetune", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertNotIn("private-input", response.text)
        self.assertFalse(self.output.exists())

    def test_finetune_router_scopes_exports_and_respects_limit(self):
        self.seed("10001", pair("older") + pair("latest"))
        self.seed("10002", pair("separate"))
        with self.frontend_client() as client:
            def post(action, **fields):
                response = client.post("/api/finetune", json={"action": action, **fields})
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("10001", response.text)
                return response.json()

            first, second = post("accounts")
            default = post("preview", account=first)
            self.assertEqual(default["limit"], 20)
            self.assertEqual(len(default["recent"]), 2)
            for invalid in (0, 101, 1.5, True):
                response = client.post("/api/finetune", json={
                    "action": "preview", "account": first, "limit": invalid,
                })
                self.assertEqual(response.status_code, 400)
            recent = post("preview", account=first, limit=1)["recent"]
            key, = recent
            self.assertIn("latest", recent[key])
            saved = post("export", account=first, keys=[key], limit=1)["saved"]
            self.assertEqual(saved, recent)
            self.assertFalse(post("preview", account=second)["saved"])
            self.assertFalse(post("remove", account=first, keys=[key])["saved"])

    def test_server_starts_without_loading_the_exporter(self):
        with (patch.dict(os.environ, {"DATA_DIR": str(self.folder)}),
              patch("frontend.server.load_dotenv"),
              patch("frontend.server.webbrowser.open", return_value=True),
              patch("frontend.server.uvicorn.Server.run") as run,
              patch("scripts.finetune.exporter.Exporter") as exporter):
            launch()
            run.assert_called_once()
            self.assertEqual(len(run.call_args.kwargs["sockets"]), 1)
            exporter.assert_not_called()
        self.assertFalse(self.db.exists())


def reply_turn(text="A short poem.", call_id="reply"):
    args = {"blocks": [{"text": text}]}
    return [
        AIMessage("", tool_calls=[{"name": "TelegramReply", "args": args, "id": call_id}]),
        ToolMessage("acknowledged", name="TelegramReply", tool_call_id=call_id),
    ]


def search_turn(query="tea shops", result="Open daily. https://example.test/tea", call_id="search"):
    return [
        AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": query}, "id": call_id}]),
        ToolMessage(result, name="web_search", tool_call_id=call_id),
        *reply_turn("Try the corner shop."),
    ]


class TrajectoryHistoryTests(unittest.TestCase):
    def test_keeps_raw_telegram_reply_and_intermediate_tools(self):
        history = [
            HumanMessage("Find tea"), *search_turn(),
            HumanMessage("Short poem"), *reply_turn(),
            HumanMessage("Plain"), AIMessage("Just text."),
        ]
        extracted = recent_trajectories(history, 20)
        self.assertEqual([question for question, _, _ in extracted], ["Find tea", "Short poem", "Plain"])
        search, direct, plain = extracted
        self.assertEqual(search[2], ["web_search", "TelegramReply"])
        self.assertEqual([message["role"] for message in search[1]], ["assistant", "tool", "assistant"])
        self.assertEqual(search[1][0]["tool_calls"][0]["function"]["name"], "web_search")
        self.assertEqual(search[1][1]["content"], "Open daily. https://example.test/tea")
        reply = search[1][-1]["tool_calls"][0]["function"]
        self.assertEqual(reply["name"], "TelegramReply")
        self.assertIn("Try the corner shop.", reply["arguments"])
        self.assertNotIn("•", reply["arguments"])
        self.assertEqual(direct[1][-1]["tool_calls"][0]["function"]["name"], "TelegramReply")
        self.assertEqual(plain[1], [{"role": "assistant", "content": "Just text."}])
        self.assertEqual(recent_pairs(history, 20)[1], ("Short poem", "A short poem."))

    def test_excludes_invalid_failed_mismatched_and_incomplete_tools(self):
        invalid = search_turn()
        invalid[0].invalid_tool_calls = [{"name": "web_search", "args": "{", "id": "bad"}]
        failed = search_turn()
        failed[1].status = "error"
        mismatched = search_turn()
        mismatched[1].tool_call_id = "other"
        history = [
            HumanMessage("invalid"), *invalid,
            HumanMessage("failed"), *failed,
            HumanMessage("mismatch"), *mismatched,
            HumanMessage("pending"), *search_turn()[:-1],
            HumanMessage("cut off"), AIMessage("partial", response_metadata={"finish_reason": "length"}),
            HumanMessage("kept"), *reply_turn("Visible"),
        ]
        extracted = recent_trajectories(history, 20)
        self.assertEqual([question for question, _, _ in extracted], ["kept"])

    def test_trims_bulky_tool_output_and_limit_zero_keeps_every_turn(self):
        bulky = "A" * 900
        history = []
        for index in range(3):
            history.extend([HumanMessage(f"Query {index}"), *search_turn(result=bulky, call_id=f"s{index}")])
        trimmed = recent_trajectories(history, 0, 800)
        self.assertEqual(len(trimmed), 3)
        content = trimmed[0][1][1]["content"]
        self.assertTrue(content.endswith(TRUNCATION_MARKER))
        self.assertEqual(content[:800], "A" * 800)
        self.assertEqual(len(recent_trajectories(history, 2, 800)), 2)
        untouched = recent_trajectories(
            [HumanMessage("Query"), *search_turn(result="short https://example.test")], 0, 800)
        self.assertEqual(untouched[0][1][1]["content"], "short https://example.test")


class TrajectoryExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = self.folder / "checkpoints.sqlite"
        self.pairs = self.folder / "fine-tuning"
        self.trajectories = self.pairs / "trajectories"

    def seed(self, thread, history):
        with SqliteSaver.from_conn_string(str(self.db)) as saver:
            saver.serde = checkpoint_serializer()
            checkpoint = empty_checkpoint()
            checkpoint["channel_values"]["messages"] = history
            return saver.put({"configurable": {"thread_id": thread, "checkpoint_ns": ""}},
                             checkpoint, {}, {})

    def test_pairs_export_stays_unchanged_when_trajectories_are_written(self):
        self.seed("10001", pair())
        pairs = Exporter(self.folder)
        account, = pairs.labels()
        key, = pairs.review(account)["recent"]
        saved = pairs.review(account, "export", [key])
        pair_path = self.folder / saved["file"]
        before = pair_path.read_bytes()
        self.seed("10001", pair() + [HumanMessage("Find tea"), *search_turn()])
        exporter = Exporter(self.folder, 0, export_format="trajectory", eval_split=0)
        exporter.review_trajectories(account, "export", export_all=True)
        self.assertEqual(pair_path.read_bytes(), before)
        self.assertEqual(json.loads(before), {"messages": [
            {"role": "user", "content": "What is a haiku?"},
            {"role": "assistant", "content": "A short poem."},
        ]})
        line = (self.trajectories / f"{account}.jsonl").read_text(encoding="utf-8").splitlines()[-1]
        record = json.loads(line)
        self.assertEqual(record["messages"][0]["role"], "system")
        self.assertIn("TelegramReply", record["messages"][0]["content"])
        self.assertEqual(record["messages"][-1]["tool_calls"][0]["function"]["name"], "TelegramReply")
        self.assertTrue(any(tool["function"]["name"] == "web_search" for tool in record["tools"]))
        self.assertTrue(any(tool["function"]["name"] == "TelegramReply" for tool in record["tools"]))

    def test_allows_https_in_tool_messages_and_blocks_secrets(self):
        history = [
            HumanMessage("Find tea"), *search_turn(),
            HumanMessage("News"), *search_turn(result="See https://www.example.test/news/world-1234567"),
            HumanMessage("Handle"), *search_turn(result="https://medium.com/@author/some-post"),
            HumanMessage("Query handle"), *search_turn(result="https://example.test?user=@author"),
            HumanMessage("Query"), *search_turn(result="https://example.test/page?id=42&name=tea"),
            HumanMessage("Route"), *search_turn(result="https://example.test/home/about"),
            HumanMessage("Dated"), *search_turn(result="https://news.example.test/2026-12-27/story"),
            HumanMessage("Nested"), *search_turn(result="https://example.test/redirect?url=https://news.example.test/story"),
            HumanMessage("Drive"), *search_turn(result="https://example.test/open?file=C:/Users/bhanu/notes.txt"),
            HumanMessage("Login"), *search_turn(result="https://example.test/redirect?url=https://user:pass@localhost/login"),
            HumanMessage("Encoded"), *search_turn(result="https://user%3Fpass@localhost/login"),
            HumanMessage("Compat"), *search_turn(
                result="https://example.test/r?u=https%3A%2F%2Fuser%3Fpass%40localhost%2Flogin"),
            HumanMessage("Query login"), *search_turn(result="https://user%3Fpass@localhost?x=1"),
            HumanMessage("Intranet"), *search_turn(result="https://user%3Fpass@intranet/login"),
            HumanMessage("Base64"), *search_turn(result="https://user:cGFzcw==@example.test/login"),
            HumanMessage("Mail me"), *search_turn(result="Write to person@example.test"),
            HumanMessage("Mail URL"), *search_turn(result="https://example.test/?email=person@example.test"),
            HumanMessage("Login URL"), *search_turn(result="https://user:secretpass@example.test/path"),
            HumanMessage("Phone URL"), *search_turn(result="https://example.test/call/+1-234-567-8901"),
            HumanMessage("Key URL"), *search_turn(result="https://example.test/token/sk-proj-abcdefgh"),
            HumanMessage("See https://example.test/private"), *reply_turn("Nope"),
            HumanMessage("Token"), *search_turn(result="sk-proj-abcdefgh"),
            HumanMessage("Path"), *search_turn(result="Saved to /home/ubuntu/secret.txt"),
        ]
        self.seed("10001", history)
        exporter = Exporter(self.folder, 0, export_format="trajectory", eval_split=0)
        account, = exporter.labels()
        preview = exporter.review_trajectories(account)
        self.assertEqual(len(preview["recent"]), 8)
        contents = [json.loads(line)["messages"] for line in preview["recent"].values()]
        tool_text = " ".join(message["content"] for messages in contents
                             for message in messages if message["role"] == "tool")
        self.assertIn("https://example.test/tea", tool_text)
        self.assertIn("https://www.example.test/news/world-1234567", tool_text)
        self.assertIn("https://medium.com/@author/some-post", tool_text)
        self.assertIn("https://example.test?user=@author", tool_text)
        self.assertIn("https://example.test/page?id=42&name=tea", tool_text)
        self.assertIn("https://example.test/home/about", tool_text)
        self.assertIn("https://news.example.test/2026-12-27/story", tool_text)
        self.assertIn("https://example.test/redirect?url=https://news.example.test/story", tool_text)
        self.assertGreaterEqual(preview["skipped_private"], 14)

    def test_deterministic_split_and_output_layout(self):
        history = []
        for index in range(5):
            history.extend([HumanMessage(f"Question {index}?"), *reply_turn(f"Answer {index}.", f"r{index}")])
        self.seed("10001", history)
        exporter = Exporter(self.folder, 0, export_format="trajectory", eval_split=0.2, seed=7)
        account, = exporter.labels()
        first = exporter.review_trajectories(account, "export", export_all=True)
        train = self.trajectories / f"{account}.train.jsonl"
        evaluation = self.trajectories / f"{account}.eval.jsonl"
        self.assertTrue(train.is_file())
        self.assertTrue(evaluation.is_file())
        self.assertFalse((self.trajectories / f"{account}.jsonl").exists())
        self.assertFalse((self.pairs / f"{account}.jsonl").exists())
        train_before, eval_before = train.read_bytes(), evaluation.read_bytes()
        self.assertEqual(len(train_before.splitlines()) + len(eval_before.splitlines()), 5)
        self.assertEqual(len(eval_before.splitlines()), 1)
        again = Exporter(self.folder, 0, export_format="trajectory", eval_split=0.2, seed=7)
        again.review_trajectories(account, "export", export_all=True)
        self.assertEqual(train.read_bytes(), train_before)
        self.assertEqual(evaluation.read_bytes(), eval_before)
        self.assertEqual(len(first["saved"]), 5)
        single = Exporter(self.folder, 0, export_format="trajectory", eval_split=0, seed=7)
        single.review_trajectories(account, "export", export_all=True)
        self.assertTrue((self.trajectories / f"{account}.jsonl").is_file())
        self.assertFalse(train.exists())
        self.assertFalse(evaluation.exists())

    def test_cli_trajectory_preview_hides_private_text(self):
        self.seed("10001", [HumanMessage("Find tea"), *search_turn(),
                            HumanMessage("Secret"), *search_turn(result="person@example.test")])

        def invoke(*args):
            with patch.dict(os.environ, {"DATA_DIR": str(self.folder)}), redirect_stdout(StringIO()) as output:
                cli(list(args))
            return output.getvalue()

        listing = invoke("--list")
        account = listing.split()[0]
        preview = invoke("--account", account, "--format", "trajectory", "--limit", "0")
        self.assertNotIn("Find tea", preview)
        self.assertNotIn("example.test", preview)
        self.assertNotIn("person@", preview)
        self.assertIn("messages", preview)
        self.assertIn("available", preview)
        self.assertFalse(self.trajectories.exists())
        exported = invoke("--account", account, "--format", "trajectory", "--limit", "0",
                          "--eval-split", "0", "--export-all")
        self.assertIn("saved in", exported)
        saved = (self.trajectories / f"{account}.jsonl").read_text(encoding="utf-8")
        self.assertIn("https://example.test/tea", saved)
        self.assertNotIn("person@example.test", saved)
