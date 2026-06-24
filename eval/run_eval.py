"""Evaluation harness.

    python -m eval.run_eval                 # run all questions
    python -m eval.run_eval --only react-vs-pae --max-iterations 6

For each question it runs the full agent, then scores the final answer by
key-fact recall: what fraction of the expected facts appear in the answer. This
is intentionally simple and transparent — the goal is to *measure* a
non-deterministic system so you can track reliability across changes, not to
build a perfect grader. (An LLM-judge could replace the substring check; the
harness shape stays the same.)

Outputs a per-question table and an aggregate score, and writes eval/results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

from src import config
from src.orchestrator import run

EVAL_DIR = Path(__file__).resolve().parent


def fact_present(answer_lower: str, fact) -> bool:
    """fact is either a string, or {'any_of': [...]} accepting any one phrasing."""
    if isinstance(fact, dict) and "any_of" in fact:
        return any(opt.lower() in answer_lower for opt in fact["any_of"])
    return str(fact).lower() in answer_lower


def score_answer(answer: str, key_facts: list) -> tuple[int, int, list[bool]]:
    al = answer.lower()
    hits = [fact_present(al, f) for f in key_facts]
    return sum(hits), len(hits), hits


def main() -> int:
    parser = argparse.ArgumentParser(description="Deep Research Agent eval harness")
    parser.add_argument("--only", help="run a single question by id")
    parser.add_argument("--max-iterations", type=int, default=config.MAX_ITERATIONS)
    args = parser.parse_args()

    if config.LLM_PROVIDER == "anthropic" and not config.ANTHROPIC_API_KEY:
        print("ERROR: ANTHROPIC_API_KEY not set (or set DRA_LLM_PROVIDER=ollama to test locally).")
        return 2

    questions = yaml.safe_load((EVAL_DIR / "questions.yaml").read_text())
    if args.only:
        questions = [q for q in questions if q["id"] == args.only]
        if not questions:
            print(f"No question with id={args.only}")
            return 1

    console = Console()
    results = []
    total_hits = total_facts = 0
    total_cost = 0.0

    for q in questions:
        console.rule(f"[bold]{q['id']}")
        # Quiet per-run trace; the eval's own output is the signal here.
        res = run(q["question"], max_iterations=args.max_iterations, quiet=True)
        hits, n, per_fact = score_answer(res.answer, q["key_facts"])
        total_hits += hits
        total_facts += n
        total_cost += res.usage.estimated_cost_usd
        results.append({
            "id": q["id"],
            "recall": hits / n if n else 0.0,
            "hits": hits,
            "facts": n,
            "iterations": res.iterations,
            "stop_reason": res.stop_reason,
            "cost_usd": round(res.usage.estimated_cost_usd, 4),
            "answer": res.answer,
        })
        console.print(f"recall {hits}/{n}  iters={res.iterations}  "
                      f"${res.usage.estimated_cost_usd:.4f}  ({res.stop_reason})")

    # --- report ----------------------------------------------------------
    table = Table(title="Eval results")
    table.add_column("question id")
    table.add_column("recall", justify="right")
    table.add_column("iters", justify="right")
    table.add_column("cost", justify="right")
    for r in results:
        recall_str = f"{r['hits']}/{r['facts']} ({r['recall']*100:.0f}%)"
        style = "green" if r["recall"] >= 0.8 else "yellow" if r["recall"] >= 0.5 else "red"
        table.add_row(r["id"], f"[{style}]{recall_str}[/]", str(r["iterations"]),
                      f"${r['cost_usd']:.4f}")
    console.print(table)

    agg = total_hits / total_facts if total_facts else 0.0
    console.print(f"\n[bold]Aggregate key-fact recall: {total_hits}/{total_facts} "
                  f"({agg*100:.1f}%)[/]   total est. cost: ${total_cost:.4f}")

    (EVAL_DIR / "results.json").write_text(json.dumps(
        {"aggregate_recall": agg, "total_cost_usd": round(total_cost, 4),
         "results": results}, indent=2))
    console.print(f"[dim]wrote {EVAL_DIR / 'results.json'}[/]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
