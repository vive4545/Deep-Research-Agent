"""LLM layer with a pluggable provider.

Public API is provider-agnostic, so the orchestrator never knows which backend
it's talking to:
  - structured(system, user, schema) -> (dict, LLMResult)   # planner / reflector
  - freeform(system, user) -> LLMResult                     # synthesizer

Backends, selected by config.LLM_PROVIDER:
  - "anthropic": Claude (claude-opus-4-8) with adaptive thinking, schema-
    constrained structured outputs (output_config.format), and prompt caching on
    the stable system prompt.
  - "ollama": a local Ollama model (free, no key) for testing the whole loop
    end-to-end. Uses Ollama's structured-output `format` field with the *same*
    JSON schema, so switching providers is a one-env-var change.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import requests

from . import config

# --- shared types --------------------------------------------------------


@dataclass
class LLMResult:
    text: str
    thinking: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass
class UsageTracker:
    """Accumulates token usage across a whole run so we can report cost."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    calls: int = 0

    def add(self, r: LLMResult) -> None:
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.cache_read_tokens += r.cache_read_tokens
        self.cache_write_tokens += r.cache_write_tokens
        self.calls += 1

    @property
    def estimated_cost_usd(self) -> float:
        if config.LLM_PROVIDER != "anthropic":
            return 0.0  # local providers (ollama) are free
        return (
            self.input_tokens / 1e6 * config.PRICE_IN_PER_MTOK
            + self.output_tokens / 1e6 * config.PRICE_OUT_PER_MTOK
            + self.cache_read_tokens / 1e6 * config.PRICE_CACHE_READ_PER_MTOK
            + self.cache_write_tokens / 1e6 * config.PRICE_CACHE_WRITE_PER_MTOK
        )


def _loads_lenient(text: str) -> dict:
    """json.loads with a fallback that extracts the first {...} block — local
    models occasionally wrap JSON in prose even under a format constraint."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


# --- public API (dispatch) ----------------------------------------------


def freeform(system: str, user: str, *, max_tokens: int = config.MAX_TOKENS_SYNTHESIS,
             effort: str = config.EFFORT) -> LLMResult:
    if config.LLM_PROVIDER == "ollama":
        text, it, ot = _ollama_chat(system, user, schema=None, max_tokens=max_tokens)
        return LLMResult(text, "", it, ot)
    return _anthropic_freeform(system, user, max_tokens=max_tokens, effort=effort)


def structured(system: str, user: str, schema: dict, *,
               max_tokens: int = config.MAX_TOKENS_STRUCTURED,
               effort: str = config.EFFORT) -> tuple[dict, LLMResult]:
    if config.LLM_PROVIDER == "ollama":
        text, it, ot = _ollama_chat(system, user, schema=schema, max_tokens=max_tokens)
        return _loads_lenient(text), LLMResult(text, "", it, ot)
    return _anthropic_structured(system, user, schema, max_tokens=max_tokens, effort=effort)


# --- Ollama backend ------------------------------------------------------


def _ollama_chat(system: str, user: str, *, schema: dict | None,
                 max_tokens: int) -> tuple[str, int, int]:
    payload: dict = {
        "model": config.OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0, "num_predict": max_tokens},
    }
    if schema is not None:
        payload["format"] = schema  # Ollama structured outputs (JSON schema)
    try:
        resp = requests.post(f"{config.OLLAMA_HOST}/api/chat", json=payload, timeout=600)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(
            f"Ollama request failed ({e}). Is the server running "
            f"('ollama serve') and is model '{config.OLLAMA_MODEL}' pulled?"
        ) from e
    data = resp.json()
    text = data.get("message", {}).get("content", "") or ""
    return text, int(data.get("prompt_eval_count", 0) or 0), int(data.get("eval_count", 0) or 0)


# --- Anthropic backend ---------------------------------------------------

_anthropic_client = None


def _client():
    global _anthropic_client
    if _anthropic_client is None:
        from anthropic import Anthropic

        _anthropic_client = Anthropic()  # reads ANTHROPIC_API_KEY from env
    return _anthropic_client


def _extract(response) -> tuple[str, str]:
    text_parts, thinking_parts = [], []
    for block in response.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "thinking":
            thinking_parts.append(getattr(block, "thinking", "") or "")
    return "".join(text_parts), "".join(thinking_parts).strip()


def _usage(response) -> tuple[int, int, int, int]:
    u = response.usage
    return (
        getattr(u, "input_tokens", 0) or 0,
        getattr(u, "output_tokens", 0) or 0,
        getattr(u, "cache_read_input_tokens", 0) or 0,
        getattr(u, "cache_creation_input_tokens", 0) or 0,
    )


def _system_block(system: str) -> list[dict]:
    # Frozen system prompt -> cache it. Volatile content goes in the user turn.
    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


def _anthropic_freeform(system: str, user: str, *, max_tokens: int, effort: str) -> LLMResult:
    resp = _client().messages.create(
        model=config.MODEL,
        max_tokens=max_tokens,
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort},
        system=_system_block(system),
        messages=[{"role": "user", "content": user}],
    )
    text, thinking = _extract(resp)
    it, ot, cr, cw = _usage(resp)
    return LLMResult(text, thinking, it, ot, cr, cw)


def _anthropic_structured(system: str, user: str, schema: dict, *,
                          max_tokens: int, effort: str) -> tuple[dict, LLMResult]:
    resp = _client().messages.create(
        model=config.MODEL,
        max_tokens=max_tokens,
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        system=_system_block(system),
        messages=[{"role": "user", "content": user}],
    )
    text, thinking = _extract(resp)
    it, ot, cr, cw = _usage(resp)
    return json.loads(text), LLMResult(text, thinking, it, ot, cr, cw)
