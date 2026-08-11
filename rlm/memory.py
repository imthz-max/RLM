"""
MemoryStore — durable, long-term facts that persist across every future
session, independent of any single conversation's history.

This is deliberately separate from session/chat-history persistence:
- Chat history grows unbounded and is scoped to one resumed session.
- MemoryStore stays small (a flat key -> value dict) and is global —
  every session, chat or one-shot, loads the same file and sees the same
  facts. It's how the agent "remembers you" across completely fresh runs,
  not just within a resumed conversation.

Backed by a plain JSON file so you can inspect/edit it by hand if needed.
Uses file locking to prevent concurrent writes from clobbering each other
(e.g. parent + subagent calling remember() at the same time).
"""

import fcntl
import json
from pathlib import Path
from typing import Dict


class MemoryStore:
    def __init__(self, path: str = "~/.rlm/memory.json"):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.facts: Dict[str, str] = self._load()

    def _load(self) -> Dict[str, str]:
        if self.path.exists():
            try:
                with open(self.path, "r") as f:
                    fcntl.flock(f, fcntl.LOCK_SH)
                    try:
                        return json.load(f)
                    finally:
                        fcntl.flock(f, fcntl.LOCK_UN)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save(self) -> None:
        with open(self.path, "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                json.dump(self.facts, f, indent=2)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def remember(self, key: str, value: str) -> str:
        """Save a fact. Overwrites if the key already exists."""
        # Reload before write to pick up changes from other processes
        self.facts = self._load()
        self.facts[key] = value
        self._save()
        return f"remembered: {key} = {value}"

    def recall(self, key: str = "") -> str:
        """Retrieve one fact by key, or all facts if key is omitted."""
        self.facts = self._load()  # refresh in case another process wrote
        if not key:
            return json.dumps(self.facts, indent=2) if self.facts else "(no memories yet)"
        return self.facts.get(key, f"(no memory stored for '{key}')")

    def forget(self, key: str) -> str:
        self.facts = self._load()
        if key in self.facts:
            del self.facts[key]
            self._save()
            return f"forgot: {key}"
        return f"(no memory stored for '{key}' to forget)"

    def as_context(self) -> str:
        """Rendered for injection into the system prompt every turn."""
        self.facts = self._load()
        if not self.facts:
            return ""
        lines = "\n".join(f"- {k}: {v}" for k, v in self.facts.items())
        return f"\n\nLong-term memory (facts saved across all past sessions):\n{lines}\n"
