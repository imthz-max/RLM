"""
PersistentREPL — a lightweight, in-process stand-in for a Jupyter kernel.

This is the "prompt-as-a-variable" abstraction: instead of stuffing everything
into a text prompt, working state (files loaded, intermediate results, tool
handles) lives as real Python objects in a namespace that persists across
turns of the agent loop.
"""

import ast
import contextlib
import io
import signal
import traceback
import types
from typing import Any, Dict, Optional

_DEFAULT_TIMEOUT = 30  # seconds — prevents infinite loops from hanging forever


class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError("Code execution timed out")


class PersistentREPL:
    def __init__(self, extra_globals: Optional[Dict[str, Any]] = None, timeout: int = _DEFAULT_TIMEOUT):
        self.globals: Dict[str, Any] = {"__name__": "__rlm__", "__builtins__": __builtins__}
        self.timeout = timeout
        if extra_globals:
            self.globals.update(extra_globals)

    def run(self, code: str) -> str:
        """Execute a code cell in the persistent namespace.

        Captures stdout/stderr like a REPL cell. If the cell ends in a bare
        expression (e.g. `run_shell("ls")` with no print/assignment), its
        value is echoed automatically — same as a real Python/Jupyter cell
        printing `Out[]`. Without this, tool-call return values that the
        model forgets to print() would silently vanish. Exceptions are
        caught and returned as output (not raised) so the agent can see and
        recover from its own mistakes.

        A signal-based timeout (default 30s) prevents infinite loops from
        hanging the process forever.
        """
        buf = io.StringIO()
        old_handler = None
        try:
            # Set up timeout (Unix only — on Windows signal.SIGALRM doesn't exist,
            # so we skip the timeout and let it run unbounded).
            if hasattr(signal, "SIGALRM"):
                old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
                signal.alarm(self.timeout)

            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                tree = ast.parse(code, mode="exec")
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    *body, last = tree.body
                    if body:
                        exec(compile(ast.Module(body=body, type_ignores=[]), "<rlm-cell>", "exec"), self.globals)
                    result = eval(compile(ast.Expression(last.value), "<rlm-cell>", "eval"), self.globals)
                    if result is not None:
                        print(repr(result))
                else:
                    exec(compile(tree, "<rlm-cell>", "exec"), self.globals)
        except _TimeoutError:
            buf.write(f"\n[rlm] execution timed out after {self.timeout}s — "
                      "possible infinite loop. Reduce work or increase timeout.")
        except Exception:
            buf.write("\n" + traceback.format_exc())
        finally:
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)  # cancel any pending alarm
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
        return buf.getvalue().strip()

    def snapshot(self) -> Dict[str, Any]:
        """Return user-defined variables (excludes dunders, builtins, callables
        injected as tools) — useful for inspecting agent state or debugging.

        Module imports are preserved so that resumed sessions don't lose
        `import`-ed names from prior turns.
        """
        return {
            k: v
            for k, v in self.globals.items()
            if not k.startswith("__") and (not callable(v) or isinstance(v, types.ModuleType))
        }
