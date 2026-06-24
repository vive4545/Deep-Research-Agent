"""Reasoning-trace logger.

Renders the agent's decision process live to the console (rich) and records a
structured JSON trace per run. This is the artifact you screen-share: it makes
the plan -> decide -> act -> reflect loop legible, including the model's
summarized thinking at each step.
"""

from __future__ import annotations

import json
import time
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

from . import config


class Trace:
    def __init__(self, question: str, quiet: bool = False):
        self.question = question
        self.console = Console(quiet=quiet)
        self.events: list[dict] = []
        self.started = time.time()

    def _record(self, kind: str, **data) -> None:
        self.events.append({"kind": kind, "t": round(time.time() - self.started, 2), **data})

    # --- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self.console.print(Rule("[bold]Deep Research Agent"))
        self.console.print(Panel(self.question, title="Question", border_style="cyan"))

    def plan_decompose(self, subs: list[str], thinking: str = "") -> None:
        self._record("decompose", sub_questions=subs, thinking=thinking)
        body = "\n".join(f"  • {s}" for s in subs)
        self.console.print(Panel(body, title="PLAN — decomposed into sub-questions",
                                 border_style="magenta"))

    def iteration(self, n: int, budget: int) -> None:
        self.console.print(Rule(f"[dim]iteration {n}/{budget}"))

    def decide(self, action, thinking: str = "") -> None:
        self._record("decide", reasoning=action.reasoning, sub_question=action.sub_question_id,
                     tool=action.tool, tool_input=action.tool_input, done=action.done,
                     thinking=thinking)
        if action.done:
            self.console.print("[yellow]DECIDE → planner signaled done[/]")
            return
        self.console.print(
            f"[bold]DECIDE[/] target=[cyan]{action.sub_question_id}[/] "
            f"tool=[green]{action.tool}[/]\n"
            f"  input: {action.tool_input}\n"
            f"  why: [dim]{action.reasoning}[/]"
        )
        if thinking:
            self.console.print(f"  [dim italic]thinking: {_clip(thinking)}[/]")

    def act(self, tool: str, result) -> None:
        self._record("act", tool=tool, is_error=result.is_error,
                     n_sources=len(result.sources),
                     content_preview=_clip(result.content, 300))
        status = "[red]error[/]" if result.is_error else "[green]ok[/]"
        self.console.print(f"[bold]ACT[/] {tool} {status} "
                           f"({len(result.sources)} source(s))")
        self.console.print(f"  [dim]{_clip(result.content, 240)}[/]")

    def reflect(self, sq_id: str, reflection, thinking: str = "") -> None:
        self._record("reflect", sub_question=sq_id, enough=reflection.enough,
                     gap=reflection.gap, hint=reflection.next_action_hint,
                     confidence=reflection.confidence, thinking=thinking)
        verdict = "[green]ENOUGH[/]" if reflection.enough else "[yellow]NEED MORE[/]"
        self.console.print(f"[bold]REFLECT[/] {sq_id} → {verdict} "
                           f"(conf={reflection.confidence:.2f})")
        if reflection.enough:
            self.console.print(f"  [dim]answer: {_clip(reflection.answer, 200)}[/]")
        else:
            self.console.print(f"  [dim]gap: {reflection.gap}[/]")
            self.console.print(f"  [dim]next: {reflection.next_action_hint}[/]")

    def stop(self, reason: str) -> None:
        self._record("stop", reason=reason)
        self.console.print(Rule(f"[bold yellow]STOP — {reason}"))

    def answer(self, text: str) -> None:
        self._record("answer", text=text)
        self.console.print(Panel(text, title="Final answer", border_style="green"))

    def summary(self, usage, iterations: int) -> None:
        self._record("summary", iterations=iterations, calls=usage.calls,
                     input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                     cache_read_tokens=usage.cache_read_tokens,
                     cache_write_tokens=usage.cache_write_tokens,
                     estimated_cost_usd=round(usage.estimated_cost_usd, 4))
        self.console.print(
            Panel(
                f"iterations: {iterations}\n"
                f"LLM calls: {usage.calls}\n"
                f"tokens in/out: {usage.input_tokens}/{usage.output_tokens}\n"
                f"cache read/write: {usage.cache_read_tokens}/{usage.cache_write_tokens}\n"
                f"estimated cost: ${usage.estimated_cost_usd:.4f}",
                title="Run summary", border_style="blue",
            )
        )

    def save(self) -> str:
        config.TRACE_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = config.TRACE_DIR / f"trace-{ts}.json"
        with open(path, "w") as fh:
            json.dump({"question": self.question, "events": self.events}, fh, indent=2)
        return str(path)


def _clip(text: str, n: int = 160) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= n else text[:n] + "…"
