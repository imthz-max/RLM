"""Minimal default tools injected into the agent's REPL namespace.
Extend this dict with your own functions (e.g. an HTTP client, a DB query
helper, an ADB wrapper for phone control) to grow what the agent can do —
no changes to agent.py needed, since tools are just callables in the namespace.
"""

import subprocess
from pathlib import Path

_MAX_OUTPUT_CHARS = 10_000  # chars — prevents a single tool call from blowing up the context window
_MAX_FILE_SIZE = 512_000    # bytes (~500 KB) — guard against reading huge files into context


def _truncate(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n\n[... truncated {len(text) - limit} chars ...]\n\n" + text[-half:]


def read_file(path: str) -> str:
    p = Path(path)
    size = p.stat().st_size
    if size > _MAX_FILE_SIZE:
        # Read only the first chunk + a warning, rather than loading the whole thing
        content = p.read_text(errors="replace")[:_MAX_OUTPUT_CHARS]
        return (
            f"[rlm] file is {size:,} bytes — showing first {_MAX_OUTPUT_CHARS:,} chars.\n"
            f"Use run_shell('head -c N {path}') for finer control.\n\n"
            + content
        )
    return p.read_text()


def write_file(path: str, content: str) -> str:
    Path(path).write_text(content)
    return f"wrote {len(content)} chars to {path}"


def run_shell(cmd: str, timeout: int = 60) -> str:
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    output = f"$ {cmd}\n{result.stdout}{result.stderr}".strip()
    return _truncate(output)
  

DEFAULT_TOOLS = {
    "read_file": read_file,
    "write_file": write_file,
    "run_shell": run_shell,
}
