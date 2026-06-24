"""vector_retrieve — semantic search over the local document index.

Backed by src/vectorstore.py (TF-IDF or sentence-transformers embeddings +
cosine similarity), so it runs fully offline with no per-call cost. Unavailable
until the index is built via `python -m ingest.ingest`."""

from __future__ import annotations

import os

from .. import config
from .base import ToolResult, ToolSource


class VectorRetrieveTool:
    name = "vector_retrieve"
    description = (
        "Semantic search over the local knowledge base of ingested documents "
        "(agent-architecture papers/notes). Use for foundational/background "
        "concepts likely in the curated corpus. Input: a search query."
    )

    def __init__(self):
        self._store = None
        try:
            if os.path.exists(config.VECTORSTORE_PATH):
                from ..vectorstore import LocalVectorStore

                self._store = LocalVectorStore.load()
        except Exception:
            self._store = None

    @property
    def available(self) -> bool:
        return self._store is not None

    def run(self, query: str) -> ToolResult:
        if not self.available:
            return ToolResult(
                content="Vector store not built. Run `python -m ingest.ingest` first.",
                is_error=True,
            )
        hits = self._store.query(query, config.RETRIEVE_TOP_K)
        if not hits:
            return ToolResult(content="No relevant passages found.", is_error=False)

        parts, sources = [], []
        for cid, text, meta, _score in hits:
            title = (meta or {}).get("title", "document")
            parts.append(f"From '{title}':\n{text.strip()}")
            sources.append(ToolSource(title=title, locator=f"kb:{cid}"))
        return ToolResult(content="\n\n---\n\n".join(parts), sources=sources)
