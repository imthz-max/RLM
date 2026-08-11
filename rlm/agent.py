"""
RLMAgent — the core loop.

Each turn: the LLM either
  (a) writes a ```python code block, which gets executed in a persistent REPL
      and the output is fed back to it, or
  (b) wraps its answer in <final>...</final> to finish.

The REPL is seeded with an `rlm(task)` function: calling it spawns a fresh
sub-agent (its own REPL, its own turn budget) that runs to completion on
`task` and returns its final answer as a plain string. That's what makes
subagents "just function calls" instead of a separate orchestration layer —
the model delegates by writing `result = rlm("do X")` like any other call.

Conversation history lives on `self.messages` and is NOT reset between
`run()` calls — call `run()` again on the same agent instance to continue
the same conversation. That's what makes chat mode work: it's just calling
run() repeatedly on one long-lived agent instead of creating a new one per
task.
"""

import re
from typing import Dict, List, Optional

from .llm import LLMProvider
from .memory import MemoryStore
from .repl import PersistentREPL

CODE_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)
FINAL_RE = re.compile(r"<final>(.*?)</final>", re.DOTALL)

_MAX_REPL_OUTPUT = 8_000  # chars — prevents a single REPL turn from blowing up the context

SYSTEM_PROMPT = """You are an RLM (Recursive Language Model) agent.
You solve tasks by writing and running Python code inside a persistent REPL.
Context (files, notes, prior results) lives as real Python variables you can
inspect and mutate — treat the REPL as working memory, not a calculator.

Rules:
- To act, write exactly one ```python fenced code block. It will be executed
  and the output (stdout/stderr/traceback) is returned to you.
- The REPL is persistent: variables and imports from earlier turns are still there.
- `rlm(task: str) -> str` is available in the REPL: it spawns an independent
  sub-agent on `task` and returns its final answer as a string. Use it to
  delegate, parallelize research/subtasks, or break down large problems.
- Tool functions available in the REPL: read_file(path), write_file(path, content),
  run_shell(cmd).
- When you have the final answer, reply with <final>your answer</final> and
  no code block. Do not mix a code block and a <final> tag in the same turn.
- Be concise. One short thought, then act.
"""

MEMORY_ADDENDUM = """
You also have long-term memory, persisted across every past and future session:
- remember(key, value): save a fact worth recalling later.
- recall(key=""): retrieve a saved fact by key, or everything if key is omitted.
- forget(key): delete a saved fact.
Use remember() on your own initiative whenever the user tells you something
worth keeping — their name, a preference, an ongoing project detail, a
decision made — don't wait to be asked.
"""


def _truncate_output(text: str, limit: int = _MAX_REPL_OUTPUT) -> str:
    """Keep the tail of REPL output (errors/results are usually at the end)."""
    if len(text) <= limit:
        return text
    return f"[... {len(text) - limit} chars truncated ...]\n" + text[-limit:]


class RLMAgent:
    def __init__(
        self,
        llm: LLMProvider,
        tools: Optional[Dict] = None,
        memory: Optional[MemoryStore] = None,
        max_turns: int = 12,
        max_depth: int = 3,
        depth: int = 0,
        verbose: bool = True,
        initial_messages: Optional[List[Dict[str, str]]] = None,
        initial_namespace: Optional[Dict] = None,
    ):
        self.llm = llm
        self.memory = memory
        self.max_turns = max_turns
        self.max_depth = max_depth
        self.depth = depth
        self.verbose = verbose
        self.tools = tools or {}

        self.repl = PersistentREPL(extra_globals=dict(self.tools))
        if initial_namespace:
            self.repl.globals.update(initial_namespace)
        self.repl.globals["rlm"] = self._spawn_subagent
        if memory is not None:
            self.repl.globals["remember"] = memory.remember
            self.repl.globals["recall"] = memory.recall
            self.repl.globals["forget"] = memory.forget

        # Conversation persists here across multiple run() calls — this is
        # what makes chat mode "just calling run() again" instead of needing
        # a separate code path.
        self.messages: List[Dict[str, str]] = initial_messages or []

    def _system_prompt(self) -> str:
        prompt = SYSTEM_PROMPT
        if self.memory is not None:
            prompt += MEMORY_ADDENDUM + self.memory.as_context()
        return prompt

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"{'  ' * self.depth}{msg}")

    def _spawn_subagent(self, task: str) -> str:
        if self.depth >= self.max_depth:
            return f"[rlm] max recursion depth ({self.max_depth}) reached — refused: {task}"
        self._log(f"-> subagent (depth {self.depth + 1}): {task[:80]}")
        child = RLMAgent(
            llm=self.llm,
            tools=self.tools,  # pass the original tools dict, not all REPL globals
            memory=self.memory,  # long-term memory is shared — same file, all depths
            max_turns=self.max_turns,
            max_depth=self.max_depth,
            depth=self.depth + 1,
            verbose=self.verbose,
        )
        return child.run(task)

    def run(self, task: str) -> str:
        """Run one task/message to completion. Safe to call repeatedly on the
        same agent instance — conversation history carries over each time,
        which is exactly what a chat loop needs."""
        self.messages.append({"role": "user", "content": task})

        for turn in range(self.max_turns):
            reply = self.llm.complete(self.messages, system=self._system_prompt())
            self._log(f"[turn {turn}] {reply[:160].strip()}")

            final = FINAL_RE.search(reply)
            if final:
                self.messages.append({"role": "assistant", "content": reply})
                return final.group(1).strip()

            code_match = CODE_BLOCK_RE.search(reply)
            if not code_match:
                self.messages.append({"role": "assistant", "content": reply})
                self.messages.append({
                    "role": "user",
                    "content": "No ```python block or <final> tag found. "
                                "Run code in a ```python block, or wrap your answer in <final></final>.",
                })
                continue

            output = self.repl.run(code_match.group(1))
            self._log(f"[repl] {output[:160].strip()}")

            self.messages.append({"role": "assistant", "content": reply})
            truncated = _truncate_output(output) if output else "(no output)"
            self.messages.append({"role": "user", "content": f"REPL output:\n{truncated}"})

        return "[rlm] max turns reached without a <final> answer."
