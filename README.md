# rlm — a minimal Recursive Language Model agent

A small, hackable implementation of the RLM pattern (the same idea behind
Prime Intellect's Prime Agent): instead of one giant prompt, the model works
inside a **persistent Python REPL**. Context lives as real variables, tools
are just functions, and delegating to a sub-agent is literally a function
call: `rlm("do this smaller task")`.

~250 lines total, no framework, three files that matter:

```
rlm/
  agent.py   # the loop: LLM -> code block -> exec -> feed output back -> repeat
  repl.py    # persistent exec() namespace ("prompt-as-a-variable")
  llm.py     # pluggable backends: Gemini / Anthropic / local (Ollama)
  tools.py   # read_file / write_file / run_shell — extend this for more
  memory.py  # long-term facts (remember/recall/forget), persisted forever
  session.py # save/restore one chat's conversation + REPL variables
  cli.py     # one-shot: `python -m rlm.cli "your task"`
  chat.py    # interactive: `python -m rlm.chat`
```

## How it works

1. The agent sends the task + a system prompt to the LLM.
2. The LLM replies with a `python` code block. That code executes in a
   persistent namespace — variables from earlier turns are still there.
3. The output (stdout/stderr/traceback) goes back to the model as the next
   message. Loop until the model wraps its answer in `<final>...</final>`.
4. Inside that namespace, `rlm(task)` is a real callable: it spins up an
   independent child `RLMAgent` (its own REPL, its own turn budget), runs it
   to completion, and returns the result as a string. That's the whole
   "recursive" part — no separate orchestrator, just a function the model
   can call whenever it wants to delegate or parallelize.

## Chat mode

```bash
python -m rlm.chat
```

Talk to it turn by turn instead of running one task and exiting. Type `exit` to quit.

```bash
python -m rlm.chat --session work     # a separate named thread
python -m rlm.chat --fresh            # ignore any saved history, start clean
```

Every exchange is auto-saved to `~/.rlm/sessions/<name>.json`. Reuse the same
`--session` name later (even after closing the terminal) and it resumes with
the full conversation intact.

## Memory — two layers

- **Session memory** (`session.py`) — this conversation's history and REPL
  variables. Scoped to one `--session` name, can grow large, resumed on demand.
- **Long-term memory** (`memory.py`) — small, durable facts saved with
  `remember(key, value)`, stored in `~/.rlm/memory.json`, and injected into
  the system prompt automatically on *every* run — chat or one-shot, any
  session name. This is what survives across completely separate runs: the
  agent proactively calls `remember()` when you tell it something worth
  keeping, and `recall()`/`forget()` to read or clear facts later.

Both are on by default. Disable long-term memory for a single one-shot run
with `--no-memory`. Sub-agents spawned via `rlm()` share the same long-term
memory file as their parent, but never inherit the parent's session/REPL
variables — a fresh sub-agent still starts with a clean REPL each time.

## Setup

```bash
pip install -r requirements.txt
```

Pick a backend — no paid API required:

- **Gemini (free tier)** — get a key at https://aistudio.google.com/apikey
  ```bash
  export GEMINI_API_KEY=your_key
  python -m rlm.cli "summarize this repo" --provider gemini
  ```
- **Local / free / no key at all** — run [Ollama](https://ollama.com) and point at it:
  ```bash
  ollama pull llama3.1
  python -m rlm.cli "summarize this repo" --provider ollama --model llama3.1
  ```
- **Anthropic** (if you have a Claude API key):
  ```bash
  export ANTHROPIC_API_KEY=your_key
  python -m rlm.cli "summarize this repo" --provider anthropic
  ```

## Using it as a library

```python
from rlm import RLMAgent, get_provider, DEFAULT_TOOLS, MemoryStore

llm = get_provider("gemini")  # reads GEMINI_API_KEY
memory = MemoryStore()         # persistent facts across sessions
agent = RLMAgent(llm=llm, tools=DEFAULT_TOOLS, memory=memory, max_turns=12, max_depth=3)
print(agent.run("Find all TODOs in this project and summarize them"))
```

## Extending it

- **New tools**: add a function to `tools.py`'s `DEFAULT_TOOLS` dict — it's
  just a name -> callable mapping injected into the REPL's globals. No
  changes to `agent.py` needed. (This is where you'd wire in ADB commands
  for phone control, a trading API client, Telegram send functions, etc.)
- **New LLM backend**: subclass `LLMProvider` in `llm.py`, implement
  `complete(messages, system) -> str`, register it in `get_provider()`.
- **Guardrails**: `max_depth` caps how deep `rlm()` can recurse (default 3),
  `max_turns` caps turns per agent before it's forced to give up.

## What this is / isn't

This is a teaching-scale core — enough to actually run and extend, not a
feature match for Prime Agent (no daemon/background sessions, no skill
packaging, no `/refine` self-editing harness, no sandboxing). `exec()` runs
with your full permissions and no sandbox — treat it like you'd treat any
agent that can run shell commands: point it at disposable directories/repos
while you're testing.
