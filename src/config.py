"""Central configuration. Everything tunable lives here so the cost/reliability
levers (model, iteration budget, thinking effort) are in one obvious place."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Model ---------------------------------------------------------------
# Opus 4.8 is the most capable model; adaptive thinking + structured outputs
# are both supported. See README "Design decisions" for why we don't downgrade.
MODEL = os.getenv("DRA_MODEL", "claude-opus-4-8")

# Thinking effort: low | medium | high | max. This is the primary cost lever —
# 'medium' is the balance point for a tight reasoning loop. Bump to 'high' for
# harder questions, drop to 'low' for cheap/fast runs.
EFFORT = os.getenv("DRA_EFFORT", "medium")

# --- LLM provider --------------------------------------------------------
# "anthropic" → Claude (production quality).
# "ollama"    → a local Ollama model — free, no API key, for testing the whole
#               agent loop end-to-end before spending on the real API.
LLM_PROVIDER = os.getenv("DRA_LLM_PROVIDER", "anthropic")
OLLAMA_HOST = os.getenv("DRA_OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("DRA_OLLAMA_MODEL", "qwen2.5-coder:7b")
OLLAMA_EMBED_MODEL = os.getenv("DRA_OLLAMA_EMBED_MODEL", "nomic-embed-text")

# --- Control loop budgets (cost control) ---------------------------------
MAX_ITERATIONS = int(os.getenv("DRA_MAX_ITERATIONS", "8"))
# Ceiling, not a floor: adaptive thinking shares this budget with the JSON
# output, so keep it generous enough that thinking never truncates the JSON.
# The model only uses what it needs.
MAX_TOKENS_STRUCTURED = 8000   # planner/reflector: small JSON + thinking headroom
MAX_TOKENS_SYNTHESIS = 6000    # final answer + thinking headroom

# Pricing per 1M tokens (Opus 4.8) — used only to print an estimated $ cost.
PRICE_IN_PER_MTOK = 5.0
PRICE_OUT_PER_MTOK = 25.0
PRICE_CACHE_READ_PER_MTOK = 0.5   # ~0.1x input
PRICE_CACHE_WRITE_PER_MTOK = 6.25  # ~1.25x input

# --- RAG / vector store --------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "ingest" / "docs"
VECTORSTORE_PATH = str(ROOT / ".vectorstore" / "index.pkl")
# Embedding backend:
#   "tfidf"  → pure scikit-learn, installs everywhere (default).
#   "ollama" → semantic embeddings via a local Ollama model (OLLAMA_EMBED_MODEL),
#              free and no torch. Great when Ollama is already running.
#   "sbert"  → sentence-transformers (needs a torch wheel for your platform).
EMBED_BACKEND = os.getenv("DRA_EMBED_BACKEND", "tfidf")
EMBED_MODEL = "all-MiniLM-L6-v2"   # used only when EMBED_BACKEND == "sbert"
CHUNK_SIZE = 900       # characters per chunk
CHUNK_OVERLAP = 150
RETRIEVE_TOP_K = 4

# --- Tool budgets --------------------------------------------------------
WEB_SEARCH_MAX_RESULTS = 5
READ_DOC_MAX_CHARS = 6000   # truncate fetched pages to control context cost

# --- Keys ----------------------------------------------------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# --- Trace output --------------------------------------------------------
TRACE_DIR = ROOT / "traces"
