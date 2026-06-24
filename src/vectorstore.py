"""A small, dependency-light local vector store.

Implements retrieval from scratch — embed, normalize, cosine similarity — rather
than pulling a heavyweight vector DB. The embedding backend is pluggable:

  - "tfidf"  : scikit-learn TF-IDF vectors. Pure-wheel, installs everywhere
               (incl. Python 3.13 / Intel macOS). The zero-friction default.
  - "sbert"  : sentence-transformers semantic embeddings. Better semantics, but
               needs a torch wheel for your platform.

Both persist to a single pickle: the chunk texts + metadata + a normalized
embedding matrix, plus whatever the backend needs to embed a query later (the
fitted TF-IDF vectorizer, or the model name to reload).
"""

from __future__ import annotations

import os
import pickle

import numpy as np

from . import config


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def _ollama_embed(texts: list[str]) -> list[list[float]]:
    import requests

    resp = requests.post(
        f"{config.OLLAMA_HOST}/api/embed",
        json={"model": config.OLLAMA_EMBED_MODEL, "input": texts},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def build(ids: list[str], texts: list[str], metas: list[dict],
          backend: str, path: str) -> int:
    """Embed all chunks with the chosen backend and persist the index."""
    if backend == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(texts).toarray().astype("float32")
        sbert_model = None
    elif backend == "ollama":
        matrix = np.asarray(_ollama_embed(texts), dtype="float32")
        vectorizer = None
        sbert_model = None
    elif backend == "sbert":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(config.EMBED_MODEL)
        matrix = np.asarray(model.encode(texts, show_progress_bar=False), dtype="float32")
        vectorizer = None
        sbert_model = config.EMBED_MODEL
    else:
        raise ValueError(f"unknown embedding backend: {backend!r}")

    data = {
        "backend": backend,
        "ids": ids,
        "texts": texts,
        "metas": metas,
        "matrix": _normalize(matrix),
        "tfidf_vectorizer": vectorizer,
        "sbert_model": sbert_model,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(data, fh)
    return len(ids)


class LocalVectorStore:
    def __init__(self, data: dict):
        self.backend = data["backend"]
        self.ids = data["ids"]
        self.texts = data["texts"]
        self.metas = data["metas"]
        self.matrix = data["matrix"]          # already normalized, (n_chunks, dim)
        self._vectorizer = data.get("tfidf_vectorizer")
        self._sbert_name = data.get("sbert_model")
        self._sbert = None                    # lazy-loaded

    @classmethod
    def load(cls, path: str = config.VECTORSTORE_PATH) -> "LocalVectorStore":
        with open(path, "rb") as fh:
            return cls(pickle.load(fh))

    def _embed_query(self, query: str) -> np.ndarray:
        if self.backend == "tfidf":
            vec = self._vectorizer.transform([query]).toarray().astype("float32")
        elif self.backend == "ollama":
            vec = np.asarray(_ollama_embed([query]), dtype="float32")
        else:  # sbert
            if self._sbert is None:
                from sentence_transformers import SentenceTransformer

                self._sbert = SentenceTransformer(self._sbert_name)
            vec = np.asarray(self._sbert.encode([query]), dtype="float32")
        return _normalize(vec)

    def query(self, text: str, k: int) -> list[tuple[str, str, dict, float]]:
        q = self._embed_query(text)               # (1, dim)
        sims = (self.matrix @ q.T).ravel()        # cosine (both normalized)
        order = np.argsort(-sims)[:k]
        return [
            (self.ids[i], self.texts[i], self.metas[i], float(sims[i]))
            for i in order
        ]
