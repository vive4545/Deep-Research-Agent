"""Synthesizer — final answer from accumulated memory, with inline citations.

Freeform (not schema-constrained) so it can write a natural, well-structured
answer. It is instructed to cite only the numbered sources it was given, which
keeps citations grounded in what the tools actually returned."""

from __future__ import annotations

from . import config, llm
from .memory import Memory

SYNTH_SYSTEM = (
    "You are the synthesizer for a research agent. Using ONLY the findings and "
    "numbered sources provided, write a clear, well-structured answer to the "
    "research question.\n\n"
    "Rules:\n"
    "- Add inline citations like [1], [2] tied to the numbered SOURCES. Cite "
    "every non-obvious claim.\n"
    "- Do NOT invent sources or cite numbers that weren't provided.\n"
    "- If the findings are thin or conflicting on a point, say so plainly rather "
    "than overstating confidence.\n"
    "- Structure the answer to address each part of the question. End with a "
    "short 'Sources' list of the citation numbers you used and their titles."
)


def synthesize(memory: Memory) -> tuple[str, llm.LLMResult]:
    result = llm.freeform(
        SYNTH_SYSTEM,
        memory.render_for_synthesis(),
        max_tokens=config.MAX_TOKENS_SYNTHESIS,
    )
    return result.text, result
