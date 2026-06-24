"""Planner — two structured LLM calls.

  decompose(): break the question into independent sub-questions (run once).
  next_action(): given current memory, choose the next sub-goal + which tool
                 to call + the exact tool input (run every loop iteration).

Both return schema-constrained JSON, so the orchestrator never parses free text.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import llm
from .memory import Memory

DECOMPOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "sub_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["sub_questions"],
    "additionalProperties": False,
}

DECOMPOSE_SYSTEM = (
    "You are the planner for a research agent. Decompose the user's question "
    "into 2-5 focused, mostly-independent sub-questions that, once answered, "
    "fully cover the original question. Prefer fewer, higher-leverage "
    "sub-questions over many shallow ones. Return only the sub-questions."
)


@dataclass
class Action:
    reasoning: str
    sub_question_id: str
    tool: str
    tool_input: str
    done: bool


def _next_action_schema(tool_names: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "sub_question_id": {"type": "string"},
            "tool": {"type": "string", "enum": tool_names},
            "tool_input": {"type": "string"},
            "done": {"type": "boolean"},
        },
        "required": ["reasoning", "sub_question_id", "tool", "tool_input", "done"],
        "additionalProperties": False,
    }


def _next_action_system(tools: dict) -> str:
    catalog = "\n".join(f"- {t.name}: {t.description}" for t in tools.values())
    return (
        "You are the planner for a research agent operating a tool-use loop.\n"
        "Given the research state, decide the single next step: pick the most "
        "valuable PENDING sub-question, choose the best tool, and write the exact "
        "tool input.\n\n"
        "Guidelines:\n"
        "- Focus on sub-questions still marked [ ].\n"
        "- read_document's input must be a URL that already appears in the findings.\n"
        "- Don't repeat a query that already produced good findings.\n"
        "- Set done=true ONLY if every sub-question is answered or no tool could "
        "make further progress.\n\n"
        f"AVAILABLE TOOLS:\n{catalog}"
    )


def decompose(question: str) -> tuple[list[str], llm.LLMResult]:
    data, result = llm.structured(
        DECOMPOSE_SYSTEM, f"Question: {question}", DECOMPOSE_SCHEMA
    )
    subs = [s.strip() for s in data["sub_questions"] if s.strip()]
    return subs, result


def next_action(memory: Memory, tools: dict) -> tuple[Action, llm.LLMResult]:
    schema = _next_action_schema(list(tools.keys()))
    system = _next_action_system(tools)
    data, result = llm.structured(system, memory.render_state(), schema)
    action = Action(
        reasoning=data["reasoning"],
        sub_question_id=data["sub_question_id"],
        tool=data["tool"],
        tool_input=data["tool_input"],
        done=data["done"],
    )
    return action, result
