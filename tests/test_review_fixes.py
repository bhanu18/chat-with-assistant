"""Regression tests for the three review findings."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deepagents.backends.utils import create_file_data
from langgraph.store.memory import InMemoryStore
from agents.skills_backend import ReadOnlySkillsBackend
from tools.code import configure_sandbox, run_code
from tools.memory import (AGENTS_PATH, ARCHIVE_PATH, IMPORTED_PATH,
                          ensure_user_memory, seed_memory, user_namespace)


class CalculatorTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        configure_sandbox(Path(self.folder.name))

    def test_calculations(self):
        for source, expected in {
            "2 + 3 * 4": "14",
            "import math\nprint(math.sqrt(81))": "9.0\n",
            "import statistics\nprint(statistics.mean([1, 2, 6]))": "3\n",
            'import json\nx = json.loads("[1,2,3]")\nprint(sum(v * v for v in x))': "14\n",
        }.items():
            with self.subTest(source=source):
                result = run_code(source)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["stdout"], expected)

    def test_escape_paths(self):
        for source in (
            "__import__.__globals__['__builtins__'].__import__('os')",
            "().__class__.__base__.__subclasses__()",
            "import os\nprint(os.name)",
            "import json\nprint(json.decoder.sys)",
            "open('anything')", "print('{0.__class__}'.format(1))",
            "import math\nf = math.sqrt\nf(4)",
        ):
            with self.subTest(source=source):
                self.assertFalse(run_code(source)["ok"])

    def test_bounds_and_environment(self):
        for source in (
            "[0] * 100000000", "2 ** 100000000", "list(range(100000000))",
            "'%100000000s' % 'x'", "import json\nprint(json.dumps([0], indent=100000000))",
        ):
            self.assertFalse(run_code(source)["ok"])
        with patch.dict(os.environ, {"REVIEW_TEST_SECRET": "do-not-inherit"}):
            with patch("tools.code.subprocess.run") as runner:
                runner.return_value.stdout = '{"ok": true, "stdout": "2"}'
                run_code("1+1")
                self.assertNotIn("REVIEW_TEST_SECRET", runner.call_args.kwargs["env"])


class SkillsTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_mutations_denied(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "SKILL.md").write_text("original", encoding="utf-8")
            backend = ReadOnlySkillsBackend(root_dir=root, virtual_mode=True)
            self.assertIsNone(backend.read("/SKILL.md").error)
            self.assertIsNone((await backend.aread("/SKILL.md")).error)
            self.assertTrue(backend.write("/new.md", "new").error)
            self.assertTrue(backend.edit("/SKILL.md", "original", "changed").error)
            self.assertTrue(backend.delete("/SKILL.md").error)
            self.assertTrue(backend.upload_files([("/SKILL.md", b"changed")])[0].error)
            self.assertTrue((await backend.awrite("/new.md", "new")).error)
            self.assertTrue((await backend.aedit("/SKILL.md", "original", "changed")).error)
            self.assertTrue((await backend.adelete("/SKILL.md")).error)
            self.assertTrue((await backend.aupload_files([("/SKILL.md", b"changed")]))[0].error)
            self.assertEqual((root / "SKILL.md").read_text(), "original")
            self.assertFalse((root / "new.md").exists())


class SeedRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_after_private_turn(self):
        for edited in (False, True):
            with self.subTest(edited=edited), TemporaryDirectory() as d:
                store = InMemoryStore()
                root = Path(d)
                seed = root / "memory.json"
                seed.write_text("{invalid", encoding="utf-8")
                await seed_memory(store, root, 123)
                await ensure_user_memory(store, 123)
                owner = user_namespace(123)
                if edited:
                    await store.aput(owner, AGENTS_PATH, create_file_data("## user\n- new fact\n"))
                    await store.aput(owner, ARCHIVE_PATH, create_file_data("new archive"))
                seed.write_text('{"memories":{"user":{"old":"recovered fact"}}}', encoding="utf-8")
                await seed_memory(store, root, 123)
                agents = (await store.aget(owner, AGENTS_PATH)).value
                if edited:
                    self.assertIn("new fact", str(agents))
                    self.assertIn("imported-memory.md", str(agents))
                    self.assertIn("recovered fact", str((await store.aget(owner, IMPORTED_PATH)).value))
                    self.assertIn("new archive", str((await store.aget(owner, ARCHIVE_PATH)).value))
                else:
                    self.assertIn("recovered fact", str(agents))
                await seed_memory(store, root, 123)
                self.assertEqual((await store.aget(owner, AGENTS_PATH)).value, agents)

    async def test_established_owner_unchanged(self):
        with TemporaryDirectory() as d:
            store = InMemoryStore()
            owner = user_namespace(123)
            value = create_file_data("existing facts")
            await store.aput(owner, AGENTS_PATH, value)
            Path(d, "memory.json").write_text('{"old":"stale"}', encoding="utf-8")
            await seed_memory(store, Path(d), 123)
            self.assertEqual((await store.aget(owner, AGENTS_PATH)).value, value)
