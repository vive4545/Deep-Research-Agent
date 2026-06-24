"""Reflector — the self-evaluation step that makes this an agent, not a pipeline.

After each tool result, it judges whether the targeted sub-question is now
sufficiently answered. If not, it names the specific gap so the next planning
step can redirect (different query, different tool, or read a source). It also
emits a short answer when the sub-question is satisfied, which gets written back
into memory and used by the synthesizer.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import llm
from .memory import Memory

REFLECT_SCHEMA = {
    "type": "object",
    "properties": {
        "enough": {"type": "boolean"},
        "answer": {"type": "string"},
        "gap": {"type": "string"},
        "next_action_hint": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["enough", "answer", "gap", "next_action_hint", "confidence"],
    "additionalProperties": False,
}

REFLECT_SYSTEM = (
    "You are the reflector/evaluator for a research agent. For ONE sub-question, "
    "judge whether the findings gathered so far are sufficient to answer it well "
    "and with grounding in sources.\n\n"
    "Return:\n"
    "- enough: true only if the sub-question can be answered confidently now.\n"
    "- answer: if enough, a concise 1-3 sentence answer grounded in the findings; "
    "else empty.\n"
    "- gap: if not enough, the specific missing piece (be concrete).\n"
    "- next_action_hint: what to try next (a sharper query, a different tool, or "
    "a specific URL to read).\n"
    "- confidence: 0.0-1.0, your confidence that 'enough' is correct.\n\n"
    "Be strict: a single vague snippet is usually NOT enough. But don't demand "
    "perfection — stop when the answer is solid."
)


@dataclass
class Reflection:
    enough: bool
    answer: str
    gap: str
    next_action_hint: str
    confidence: float


def reflect(memory: Memory, sq_id: str) -> tuple[Reflection, llm.LLMResult]:
    sq = memory.get_sub_question(sq_id)
    findings = memory.findings_for(sq_id)
    findings_text = "\n\n".join(
        f"(via {f.tool}, query={f.query!r})\n{f.content}" for f in findings
    ) or "(no findings yet)"

    user = (
        f"OVERALL QUESTION: {memory.question}\n\n"
        f"SUB-QUESTION ({sq_id}): {sq.text if sq else sq_id}\n\n"
        f"FINDINGS FOR THIS SUB-QUESTION:\n{findings_text}"
    )
    data, result = llm.structured(REFLECT_SYSTEM, user, REFLECT_SCHEMA)
    reflection = Reflection(
        enough=data["enough"],
        answer=data["answer"],
        gap=data["gap"],
        next_action_hint=data["next_action_hint"],
        confidence=float(data["confidence"]),
    )
    return reflection, result
