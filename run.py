#!/usr/bin/env python3
"""CLI entrypoint for the Deep Research Agent.

    python run.py "Compare ReAct and Plan-and-Execute agent architectures, and when each fails"
    python run.py "..." --max-iterations 6
"""

from __future__ import annotations

import argparse
import sys

from src import config
from src.orchestrator import run


def main() -> int:
    parser = argparse.ArgumentParser(description="Deep Research Agent")
    parser.add_argument("question", nargs="?", help="the research question")
    parser.add_argument("--max-iterations", type=int, default=config.MAX_ITERATIONS,
                        help=f"control-loop budget (default {config.MAX_ITERATIONS})")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress the live reasoning trace")
    args = parser.parse_args()

    if config.LLM_PROVIDER == "anthropic" and not config.ANTHROPIC_API_KEY:
        print("ERROR: ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in, "
              "or set DRA_LLM_PROVIDER=ollama to test locally with no key.")
        return 2

    question = args.question or input("Research question: ").strip()
    if not question:
        print("No question provided.")
        return 1

    result = run(question, max_iterations=args.max_iterations, quiet=args.quiet)

    if args.quiet:
        print(result.answer)
    print(f"\n[trace saved to {result.trace_path}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
