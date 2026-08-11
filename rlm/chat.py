"""
Interactive chat mode: talk to the RLM agent turn by turn like a normal
chatbot, instead of running one task and exiting.

Two kinds of memory are wired in automatically:
  - Session memory: this conversation's full history + REPL variables,
    saved after every exchange. Close the terminal, reopen, run with the
    same --session name, and it resumes exactly where you left off.
  - Long-term memory: facts the agent saves with remember() (name,
    preferences, ongoing project details) that persist forever, across
    every session — not just the one being resumed.

Usage:
    python -m rlm.chat                       # chat, session "default"
    python -m rlm.chat --session work         # a separate named thread
    python -m rlm.chat --fresh                # ignore saved history, start clean
"""

import argparse

from .agent import RLMAgent
from .llm import get_provider
from .memory import MemoryStore
from .session import Session
from .tools import DEFAULT_TOOLS


def main():
    parser = argparse.ArgumentParser(description="Chat with your RLM agent")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "anthropic", "ollama"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--session", default="default", help="Session name — reuse it to resume a conversation")
    parser.add_argument("--fresh", action="store_true", help="Ignore saved session history, start clean")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-depth", type=int, default=3)
    args = parser.parse_args()

    kwargs = {"model": args.model} if args.model else {}
    llm = get_provider(args.provider, **kwargs)
    memory = MemoryStore()
    session = Session(name=args.session)

    saved = {"conversation": [], "variables": {}} if args.fresh else session.load()

    agent = RLMAgent(
        llm=llm,
        tools=DEFAULT_TOOLS,
        memory=memory,
        max_turns=args.max_turns,
        max_depth=args.max_depth,
        verbose=False,
        initial_messages=saved["conversation"],
        initial_namespace=saved["variables"],
    )

    resumed = f" — resumed, {len(saved['conversation'])} prior messages" if saved["conversation"] else ""
    print(f"rlm chat — session '{args.session}'{resumed}. Type 'exit' to quit.\n")

    try:
        while True:
            try:
                user_input = input("you> ").strip()
            except EOFError:
                break
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break

            try:
                reply = agent.run(user_input)
            except Exception as e:
                print(f"\n[rlm] that turn failed: {e}\n")
                session.save(agent.messages, agent.repl.snapshot())
                continue

            print(f"\nrlm> {reply}\n")
            session.save(agent.messages, agent.repl.snapshot())
    except KeyboardInterrupt:
        print("\n(interrupted)")
    finally:
        session.save(agent.messages, agent.repl.snapshot())
        print(f"\nsession saved as '{args.session}' — resume with: python -m rlm.chat --session {args.session}")


if __name__ == "__main__":
    main()
