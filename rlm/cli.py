import argparse

from .agent import RLMAgent
from .llm import get_provider
from .memory import MemoryStore
from .tools import DEFAULT_TOOLS


def main():
    parser = argparse.ArgumentParser(description="RLM — a minimal Recursive Language Model agent")
    parser.add_argument("task", help="Task for the agent to perform")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "anthropic", "ollama"])
    parser.add_argument("--model", default=None, help="Override the default model for the provider")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-depth", type=int, default=3, help="Max sub-agent recursion depth")
    parser.add_argument("--no-memory", action="store_true", help="Disable long-term memory for this run")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    kwargs = {"model": args.model} if args.model else {}
    llm = get_provider(args.provider, **kwargs)

    agent = RLMAgent(
        llm=llm,
        tools=DEFAULT_TOOLS,
        memory=None if args.no_memory else MemoryStore(),
        max_turns=args.max_turns,
        max_depth=args.max_depth,
        verbose=not args.quiet,
    )

    result = agent.run(args.task)
    print("\n=== FINAL ===")
    print(result)


if __name__ == "__main__":
    main()
