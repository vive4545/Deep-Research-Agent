"""Offline unit tests — no API key or network required.

    python -m pytest tests/        (or: python tests/test_core.py)

Covers the deterministic plumbing: memory operations, source dedup, chunking,
citation rendering, and the eval scorer. The LLM-driven loop is exercised
end-to-end by eval/run_eval.py (which does need a key).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.memory import Memory


def test_subquestion_lifecycle():
    m = Memory("q")
    m.set_sub_questions(["a", "b"])
    assert not m.all_answered
    assert len(m.pending) == 2
    m.mark_answered("q1", "ans")
    assert m.get_sub_question("q1").status == "answered"
    assert not m.all_answered
    m.mark_answered("q2")
    assert m.all_answered


def test_source_dedup_keeps_stable_citation_number():
    m = Memory("q")
    id1 = m.add_source("Doc", "http://x", "web_search")
    id2 = m.add_source("Doc again", "http://x", "web_search")  # same locator
    id3 = m.add_source("Other", "http://y", "web_search")
    assert id1 == id2 == 1
    assert id3 == 2
    assert len(m.sources) == 2


def test_findings_partitioned_by_subquestion():
    m = Memory("q")
    m.set_sub_questions(["a", "b"])
    m.add_finding("q1", "vector_retrieve", "a?", "finding A", [1])
    m.add_finding("q2", "web_search", "b?", "finding B", [2])
    assert len(m.findings_for("q1")) == 1
    assert m.findings_for("q1")[0].content == "finding A"


def test_render_state_marks_progress():
    m = Memory("Top question")
    m.set_sub_questions(["a", "b"])
    m.mark_answered("q1", "done")
    state = m.render_state()
    assert "[x] q1" in state
    assert "[ ] q2" in state
    assert "Top question" in state


def test_chunking():
    from ingest.ingest import chunk

    text = "x" * 2000
    chunks = chunk(text, size=900, overlap=150)
    assert len(chunks) >= 2
    assert all(len(c) <= 900 for c in chunks)
    # overlap means consecutive chunks share a tail/head
    assert chunks[0][-150:] == chunks[1][:150]


def test_eval_scorer():
    from eval.run_eval import score_answer

    answer = "ReAct interleaves reasoning and acting; it can loop."
    facts = [{"any_of": ["interleav", "thought"]}, {"any_of": ["loop", "stuck"]},
             {"any_of": ["replan", "rigid"]}]
    hits, n, per = score_answer(answer, facts)
    assert n == 3
    assert hits == 2
    assert per == [True, True, False]


def _run_all():
    fns = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
