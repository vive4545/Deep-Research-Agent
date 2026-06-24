"""Working memory for a research run.

This is what turns a sequence of tool calls into an *agent*: every LLM call
(plan, reflect, synthesize) reads from this shared scratchpad, so later
reasoning is grounded in everything found earlier. It also tracks sub-question
status (the loop's stopping condition) and sources (for citations).

Serializable to JSON so runs are inspectable and resumable.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class SubQuestion:
    id: str
    text: str
    status: str = "pending"   # pending | answered
    answer: str = ""          # short synthesized answer once enough is known


@dataclass
class Finding:
    sub_question_id: str
    tool: str
    query: str
    content: str
    source_ids: list[int] = field(default_factory=list)


@dataclass
class Source:
    id: int
    title: str
    locator: str   # URL for web/doc, or doc-chunk id for vector retrieval
    tool: str


class Memory:
    def __init__(self, question: str):
        self.question = question
        self.sub_questions: list[SubQuestion] = []
        self.findings: list[Finding] = []
        self.sources: list[Source] = []
        self._next_source_id = 1

    # --- sub-questions ---------------------------------------------------
    def set_sub_questions(self, texts: list[str]) -> None:
        self.sub_questions = [
            SubQuestion(id=f"q{i+1}", text=t) for i, t in enumerate(texts)
        ]

    def get_sub_question(self, sq_id: str) -> SubQuestion | None:
        return next((s for s in self.sub_questions if s.id == sq_id), None)

    def mark_answered(self, sq_id: str, answer: str = "") -> None:
        sq = self.get_sub_question(sq_id)
        if sq:
            sq.status = "answered"
            if answer:
                sq.answer = answer

    @property
    def all_answered(self) -> bool:
        return bool(self.sub_questions) and all(
            s.status == "answered" for s in self.sub_questions
        )

    @property
    def pending(self) -> list[SubQuestion]:
        return [s for s in self.sub_questions if s.status == "pending"]

    # --- findings & sources ---------------------------------------------
    def add_source(self, title: str, locator: str, tool: str) -> int:
        # Dedupe by locator so the same URL/chunk keeps a stable citation number.
        for s in self.sources:
            if s.locator == locator:
                return s.id
        sid = self._next_source_id
        self._next_source_id += 1
        self.sources.append(Source(id=sid, title=title, locator=locator, tool=tool))
        return sid

    def add_finding(self, sub_question_id: str, tool: str, query: str,
                    content: str, source_ids: list[int]) -> None:
        self.findings.append(
            Finding(sub_question_id, tool, query, content, source_ids)
        )

    def findings_for(self, sq_id: str) -> list[Finding]:
        return [f for f in self.findings if f.sub_question_id == sq_id]

    # --- prompt rendering ------------------------------------------------
    def render_state(self) -> str:
        """Compact view of progress, fed to the planner each iteration."""
        lines = [f"RESEARCH QUESTION: {self.question}", "", "SUB-QUESTIONS:"]
        for s in self.sub_questions:
            mark = "[x]" if s.status == "answered" else "[ ]"
            lines.append(f"  {mark} {s.id}: {s.text}")
            if s.answer:
                lines.append(f"        -> {s.answer}")
        lines.append("")
        if self.findings:
            lines.append("FINDINGS SO FAR:")
            for f in self.findings:
                cites = "".join(f"[{i}]" for i in f.source_ids)
                snippet = f.content.strip().replace("\n", " ")
                if len(snippet) > 400:
                    snippet = snippet[:400] + "…"
                lines.append(f"  ({f.sub_question_id}, via {f.tool}) {snippet} {cites}")
        else:
            lines.append("FINDINGS SO FAR: (none yet)")
        return "\n".join(lines)

    def render_for_synthesis(self) -> str:
        """Fuller view with sources, fed to the synthesizer."""
        lines = [f"QUESTION: {self.question}", "", "FINDINGS:"]
        for f in self.findings:
            cites = "".join(f"[{i}]" for i in f.source_ids)
            lines.append(f"- {f.content.strip()} {cites}")
        lines.append("")
        lines.append("SOURCES:")
        for s in self.sources:
            lines.append(f"  [{s.id}] {s.title} — {s.locator}")
        return "\n".join(lines)

    # --- persistence -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "sub_questions": [asdict(s) for s in self.sub_questions],
            "findings": [asdict(f) for f in self.findings],
            "sources": [asdict(s) for s in self.sources],
        }

    def save(self, path) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)
