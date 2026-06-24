"""Build the local vector index from the corpus (ingest/docs/*.md).

    python -m ingest.ingest                          # default TF-IDF backend
    DRA_EMBED_BACKEND=sbert python -m ingest.ingest  # sentence-transformers

Chunks each doc with overlap, embeds every chunk, and writes a single pickle
index that the `vector_retrieve` tool loads. Re-running is idempotent (it
overwrites the index).
"""

from __future__ import annotations

from pathlib import Path

from src import config
from src.vectorstore import build


def chunk(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def main() -> None:
    docs = sorted(config.DOCS_DIR.glob("*.md"))
    if not docs:
        print(f"No .md files in {config.DOCS_DIR}")
        return

    ids, texts, metas = [], [], []
    for path in docs:
        title = _title(path)
        for i, ch in enumerate(chunk(path.read_text(), config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
            ids.append(f"{path.stem}-{i}")
            texts.append(ch)
            metas.append({"title": title, "source_file": path.name})

    n = build(ids, texts, metas, backend=config.EMBED_BACKEND, path=config.VECTORSTORE_PATH)
    print(f"Ingested {n} chunks from {len(docs)} docs using '{config.EMBED_BACKEND}' "
          f"backend -> {config.VECTORSTORE_PATH}")


def _title(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem.replace("_", " ").title()


if __name__ == "__main__":
    main()
