#!/usr/bin/env bash
#
# One command to run the whole project: sets up the venv, installs deps, builds
# the vector index, and runs the agent — all in one go.
#
#   ./run.sh                     # run the demo question
#   ./run.sh "your question?"    # run a custom question
#   ./run.sh eval                # run the evaluation harness
#   ./run.sh test                # run the offline unit tests
#
# Defaults to a LOCAL Ollama model so it works with NO API key.
# Switch to Claude:  DRA_LLM_PROVIDER=anthropic ./run.sh "..."
#
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

# 1) venv + dependencies (installed once; reinstalled if requirements change)
if [ ! -d .venv ]; then
  echo "[setup] creating virtualenv…"
  "$PYTHON" -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate
if [ ! -f .venv/.deps-installed ] || [ requirements.txt -nt .venv/.deps-installed ]; then
  echo "[setup] installing dependencies…"
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
  touch .venv/.deps-installed
fi

# 2) provider: default to local Ollama (no API key needed)
export DRA_LLM_PROVIDER="${DRA_LLM_PROVIDER:-ollama}"
OLLAMA_HOST="${DRA_OLLAMA_HOST:-http://localhost:11434}"
if [ "$DRA_LLM_PROVIDER" = "ollama" ]; then
  if ! curl -s --max-time 3 "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
    echo "[warn] Ollama not reachable at $OLLAMA_HOST — start it with 'ollama serve'."
  fi
fi

# 3) build the vector index once
if [ ! -f .vectorstore/index.pkl ]; then
  echo "[setup] building vector index…"
  python -m ingest.ingest
fi

# 4) dispatch
case "${1:-}" in
  test)  python tests/test_core.py ;;
  eval)  shift || true; python -m eval.run_eval "$@" ;;
  "")    python run.py "Compare ReAct and Plan-and-Execute agent architectures, and when each fails" ;;
  *)     python run.py "$@" ;;
esac
