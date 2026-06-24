"""The orchestrator — the control loop that IS the agent.

This is the heart of the project. It implements a hybrid of Plan-and-Execute and
ReAct: the question is decomposed up front (Plan), then a ReAct-style inner loop
runs plan -> decide -> act -> reflect -> update against shared memory until the
agent is confident or it hits the iteration budget (cost control).

    decompose question -> sub-questions
    while not done and iterations < budget:
        action     = PLAN/DECIDE  (next sub-goal + tool + input)
        result     = ACT          (call the tool)
        memory.add(result)        (UPDATE)
        reflection = REFLECT       (enough? gap? redirect?)  <- the agentic core
        if reflection.enough: mark sub-question answered
        if all answered: done
    answer = SYNTHESIZE(memory)
"""

from __future__ import annotations

from dataclasses import dataclass

from . import config, planner, reflector, synthesizer
from .llm import UsageTracker
from .memory import Memory
from .tools.base import available_tools, build_registry
from .trace import Trace


@dataclass
class RunResult:
    answer: str
    memory: Memory
    usage: UsageTracker
    iterations: int
    stop_reason: str
    trace_path: str


def run(question: str, *, max_iterations: int | None = None,
        quiet: bool = False) -> RunResult:
    budget = max_iterations or config.MAX_ITERATIONS
    usage = UsageTracker()
    memory = Memory(question)
    tr = Trace(question, quiet=quiet)
    tr.start()

    registry = build_registry()
    tools = available_tools(registry)
    if not tools:
        raise RuntimeError(
            "No tools available. Set TAVILY_API_KEY and/or run "
            "`python -m ingest.ingest` to populate the vector store."
        )

    # --- PLAN: decompose -------------------------------------------------
    subs, r = planner.decompose(question)
    usage.add(r)
    memory.set_sub_questions(subs)
    tr.plan_decompose(subs, thinking=r.thinking)

    stop_reason = "completed"
    iterations = 0
    while iterations < budget:
        if memory.all_answered:
            stop_reason = "all sub-questions answered (confident)"
            break

        iterations += 1
        tr.iteration(iterations, budget)

        # Gate read_document: only offer it once a real URL has been discovered
        # (e.g. via web_search). Otherwise a model — especially a small local
        # one — will invent URLs to "read". A structural fix (drop it from the
        # planner's tool schema) beats hoping the prompt is obeyed.
        offered = dict(tools)
        if "read_document" in offered and not any(
            s.locator.startswith(("http://", "https://")) for s in memory.sources
        ):
            offered.pop("read_document")

        # --- DECIDE: next sub-goal + tool -------------------------------
        action, r = planner.next_action(memory, offered)
        usage.add(r)
        tr.decide(action, thinking=r.thinking)

        if action.done:
            stop_reason = "planner decided no further progress possible"
            break

        sq_id = action.sub_question_id
        if memory.get_sub_question(sq_id) is None:
            # Planner referenced an unknown id; skip rather than crash.
            continue

        tool = tools.get(action.tool)
        if tool is None:
            continue

        # --- ACT: call the tool -----------------------------------------
        result = tool.run(action.tool_input)
        tr.act(action.tool, result)

        # --- UPDATE: write to memory ------------------------------------
        source_ids = [
            memory.add_source(s.title, s.locator, action.tool) for s in result.sources
        ]
        memory.add_finding(sq_id, action.tool, action.tool_input,
                           result.content, source_ids)

        # --- REFLECT: self-evaluation (the agentic core) ----------------
        reflection, r = reflector.reflect(memory, sq_id)
        usage.add(r)
        tr.reflect(sq_id, reflection, thinking=r.thinking)

        if reflection.enough and reflection.confidence >= 0.6:
            memory.mark_answered(sq_id, reflection.answer)

    # Loop exited. If a break already set a specific reason, keep it; otherwise
    # the loop ran to the budget edge — classify by final state.
    if stop_reason == "completed":
        stop_reason = ("all sub-questions answered (confident)"
                       if memory.all_answered else f"hit iteration budget ({budget})")
    tr.stop(stop_reason)

    # --- SYNTHESIZE ------------------------------------------------------
    answer, r = synthesizer.synthesize(memory)
    usage.add(r)
    tr.answer(answer)
    tr.summary(usage, iterations)
    trace_path = tr.save()

    return RunResult(answer, memory, usage, iterations, stop_reason, trace_path)
