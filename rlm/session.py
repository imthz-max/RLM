"""
Session — save/restore a single chat session's conversation history and
REPL variables, so closing the terminal and reopening it picks up exactly
where you left off.

This is distinct from MemoryStore: a session is scoped to one named thread
(default "default") and holds the full turn-by-turn transcript, which can
grow large. MemoryStore holds small, durable facts shared across every
session. Use both together for what actually feels like "the agent
remembers me" — session for continuity, MemoryStore for facts that outlive
any single conversation.
"""

import json
import os
import tempfile
import sys
from pathlib import Path
from typing import Any, Dict, List


def _json_safe(value: Any) -> bool:
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


class Session:
    def __init__(self, name: str = "default", session_dir: str = "~/.rlm/sessions"):
        self.dir = Path(session_dir).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{name}.json"

    def load(self) -> Dict[str, Any]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        return {"conversation": [], "variables": {}}

    def save(self, conversation: List[Dict[str, str]], namespace: Dict[str, Any]) -> None:
        # Only plain-data variables survive a save — functions, open file
        # handles, etc. aren't serializable and are silently dropped. Tools
        # are re-injected fresh on load anyway, so this only affects data
        # the model itself assigned (e.g. `files = [...]`).
        safe_vars = {}
        dropped = []
        for k, v in namespace.items():
            if _json_safe(v):
                safe_vars[k] = v
            else:
                dropped.append(k)
        if dropped:
            print(
                f"[rlm] session save: dropped {len(dropped)} non-serializable "
                f"variable(s): {', '.join(dropped)}",
                file=sys.stderr,
            )
        payload = {"conversation": conversation, "variables": safe_vars}
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent, delete=False
            ) as output:
                temporary_path = Path(output.name)
                json.dump(payload, output, indent=2, ensure_ascii=True)
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
