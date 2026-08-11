"""
Tests for the rlm package.

Covers the core components: PersistentREPL, MemoryStore, Session, agent loop,
and tool safety guards. The LLM is mocked so no API key is needed to run tests.

Run with:
    python -m pytest tests/ -v
"""

import json
import os
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from rlm.agent import RLMAgent, FINAL_RE, CODE_BLOCK_RE
from rlm.llm import LLMProvider
from rlm.memory import MemoryStore
from rlm.repl import PersistentREPL
from rlm.session import Session
from rlm.tools import read_file, write_file, run_shell, _truncate


# ---------------------------------------------------------------------------
# PersistentREPL
# ---------------------------------------------------------------------------

class TestPersistentREPL(unittest.TestCase):
    def setUp(self):
        self.repl = PersistentREPL()

    def test_basic_execution(self):
        out = self.repl.run("x = 2 + 3\nprint(x)")
        self.assertIn("5", out)

    def test_persistence_across_runs(self):
        self.repl.run("counter = 10")
        out = self.repl.run("counter += 1\nprint(counter)")
        self.assertIn("11", out)

    def test_bare_expression_echoed(self):
        out = self.repl.run("42")
        self.assertIn("42", out)

    def test_exception_captured_not_raised(self):
        out = self.repl.run("1 / 0")
        self.assertIn("ZeroDivisionError", out)

    def test_extra_globals_injected(self):
        repl = PersistentREPL(extra_globals={"greet": lambda: "hello"})
        out = repl.run("greet()")
        self.assertIn("hello", out)

    def test_snapshot_preserves_data(self):
        self.repl.run("result = [1, 2, 3]")
        snap = self.repl.snapshot()
        self.assertEqual(snap["result"], [1, 2, 3])

    def test_snapshot_excludes_callables(self):
        self.repl.run("def my_func(): pass")
        snap = self.repl.snapshot()
        self.assertNotIn("my_func", snap)

    def test_snapshot_preserves_imported_modules(self):
        """Item 2 regression: imported modules must survive snapshot()."""
        self.repl.run("import os")
        snap = self.repl.snapshot()
        self.assertIn("os", snap)
        self.assertIsInstance(snap["os"], types.ModuleType)

    def test_timeout_on_infinite_loop(self):
        """Item 6 regression: infinite loops should time out, not hang."""
        repl = PersistentREPL(timeout=2)
        out = repl.run("while True: pass")
        self.assertIn("timed out", out)


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------

class TestMemoryStore(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.path = os.path.join(self.tmpdir, "memory.json")
        self.mem = MemoryStore(path=self.path)

    def test_remember_and_recall(self):
        self.mem.remember("name", "Alice")
        self.assertEqual(self.mem.recall("name"), "Alice")

    def test_recall_missing_key(self):
        result = self.mem.recall("nonexistent")
        self.assertIn("no memory", result)

    def test_recall_all(self):
        self.mem.remember("a", "1")
        self.mem.remember("b", "2")
        all_facts = self.mem.recall()
        self.assertIn("a", all_facts)
        self.assertIn("b", all_facts)

    def test_forget(self):
        self.mem.remember("temp", "value")
        self.mem.forget("temp")
        self.assertIn("no memory", self.mem.recall("temp"))

    def test_forget_missing_key(self):
        result = self.mem.forget("nonexistent")
        self.assertIn("no memory", result)

    def test_persistence_across_instances(self):
        self.mem.remember("key", "value")
        mem2 = MemoryStore(path=self.path)
        self.assertEqual(mem2.recall("key"), "value")

    def test_as_context_empty(self):
        self.assertEqual(self.mem.as_context(), "")

    def test_as_context_with_facts(self):
        self.mem.remember("project", "rlm")
        ctx = self.mem.as_context()
        self.assertIn("project", ctx)
        self.assertIn("rlm", ctx)


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class TestSession(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.session = Session(name="test", session_dir=self.tmpdir)

    def test_load_empty(self):
        data = self.session.load()
        self.assertEqual(data["conversation"], [])
        self.assertEqual(data["variables"], {})

    def test_save_and_load(self):
        convo = [{"role": "user", "content": "hello"}]
        ns = {"x": 42, "items": ["a", "b"]}
        self.session.save(convo, ns)
        data = self.session.load()
        self.assertEqual(data["conversation"], convo)
        self.assertEqual(data["variables"]["x"], 42)

    def test_non_serializable_dropped_with_warning(self):
        """Item 3 regression: non-serializable vars should be dropped with a warning."""
        convo = []
        ns = {"good": 123, "bad": lambda: None}
        # Should not raise, should print a warning to stderr
        import io
        import sys
        captured = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = captured
        try:
            self.session.save(convo, ns)
        finally:
            sys.stderr = old_stderr
        warning = captured.getvalue()
        self.assertIn("dropped", warning)
        self.assertIn("bad", warning)
        # Verify only 'good' was persisted
        data = self.session.load()
        self.assertIn("good", data["variables"])
        self.assertNotIn("bad", data["variables"])


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class TestTools(unittest.TestCase):
    def test_truncate_short(self):
        self.assertEqual(_truncate("hello", limit=100), "hello")

    def test_truncate_long(self):
        text = "x" * 20_000
        result = _truncate(text, limit=1000)
        self.assertIn("truncated", result)
        self.assertTrue(len(result) < len(text))

    def test_read_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("hello world")
            f.flush()
            content = read_file(f.name)
        self.assertEqual(content, "hello world")
        os.unlink(f.name)

    def test_write_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            path = f.name
        result = write_file(path, "new content")
        self.assertIn("wrote", result)
        with open(path) as f:
            self.assertEqual(f.read(), "new content")
        os.unlink(path)

    def test_run_shell(self):
        out = run_shell("echo hello")
        self.assertIn("hello", out)

    def test_run_shell_truncates_large_output(self):
        """Item 4 regression: large shell output should be truncated."""
        # Generate output larger than the truncation limit
        out = run_shell("python3 -c \"print('x' * 20000)\"")
        self.assertTrue(len(out) < 20_000)


# ---------------------------------------------------------------------------
# Agent (with mocked LLM)
# ---------------------------------------------------------------------------

class MockLLM(LLMProvider):
    """LLM that returns pre-scripted replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.call_count = 0

    def complete(self, messages, system=""):
        reply = self.replies[min(self.call_count, len(self.replies) - 1)]
        self.call_count += 1
        return reply


class TestRLMAgent(unittest.TestCase):
    def test_immediate_final(self):
        llm = MockLLM(["<final>the answer</final>"])
        agent = RLMAgent(llm=llm, verbose=False)
        result = agent.run("what is 2+2?")
        self.assertEqual(result, "the answer")

    def test_code_then_final(self):
        llm = MockLLM([
            "```python\nx = 2 + 3\nprint(x)\n```",
            "<final>5</final>",
        ])
        agent = RLMAgent(llm=llm, verbose=False)
        result = agent.run("compute 2+3")
        self.assertEqual(result, "5")
        self.assertEqual(llm.call_count, 2)

    def test_no_code_no_final_prompts_retry(self):
        llm = MockLLM([
            "I think the answer is 42",  # no code or final tag
            "<final>42</final>",
        ])
        agent = RLMAgent(llm=llm, verbose=False)
        result = agent.run("what?")
        self.assertEqual(result, "42")
        # Should have added a "no code block" nudge
        self.assertTrue(any("No ```python" in m["content"] for m in agent.messages if m["role"] == "user"))

    def test_max_turns_limit(self):
        llm = MockLLM(["```python\nprint('loop')\n```"] * 100)
        agent = RLMAgent(llm=llm, max_turns=3, verbose=False)
        result = agent.run("do something")
        self.assertIn("max turns", result)

    def test_subagent_recursion_depth_limit(self):
        llm = MockLLM(["<final>done</final>"])
        agent = RLMAgent(llm=llm, max_depth=2, depth=2, verbose=False)
        result = agent._spawn_subagent("test")
        self.assertIn("max recursion depth", result)

    def test_conversation_persists_across_runs(self):
        llm = MockLLM([
            "<final>first answer</final>",
            "<final>second answer</final>",
        ])
        agent = RLMAgent(llm=llm, verbose=False)
        agent.run("first question")
        agent.run("second question")
        user_messages = [m["content"] for m in agent.messages if m["role"] == "user"]
        self.assertIn("first question", user_messages)
        self.assertIn("second question", user_messages)

    def test_tools_accessible_in_repl(self):
        tools = {"add": lambda a, b: a + b}
        llm = MockLLM([
            "```python\nresult = add(3, 4)\nprint(result)\n```",
            "<final>7</final>",
        ])
        agent = RLMAgent(llm=llm, tools=tools, verbose=False)
        result = agent.run("add 3 and 4")
        self.assertEqual(result, "7")


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

class TestRegexPatterns(unittest.TestCase):
    def test_code_block_regex(self):
        text = "Here's some code:\n```python\nprint('hi')\n```\nDone."
        match = CODE_BLOCK_RE.search(text)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "print('hi')\n")

    def test_final_regex(self):
        text = "The result is <final>42</final>"
        match = FINAL_RE.search(text)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "42")


if __name__ == "__main__":
    unittest.main()
