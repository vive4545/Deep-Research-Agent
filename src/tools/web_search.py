"""web_search — wraps the Tavily search API (agent-friendly, ranked results).

Gracefully unavailable when TAVILY_API_KEY is unset: the planner is told only
about available tools, so the agent falls back to vector_retrieve."""

from __future__ import annotations

from .. import config
from .base import ToolResult, ToolSource


class WebSearchTool:
    name = "web_search"
    description = (
        "Search the live web for current, niche, or post-training-cutoff "
        "information. Use when the knowledge base is insufficient or the "
        "question needs up-to-date facts. Input: a focused search query."
    )

    def __init__(self):
        self._client = None
        if config.TAVILY_API_KEY:
            try:
                from tavily import TavilyClient

                self._client = TavilyClient(api_key=config.TAVILY_API_KEY)
            except Exception:
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def run(self, query: str) -> ToolResult:
        if not self.available:
            return ToolResult(
                content="web_search unavailable (set TAVILY_API_KEY).",
                is_error=True,
            )
        try:
            resp = self._client.search(
                query=query,
                max_results=config.WEB_SEARCH_MAX_RESULTS,
                search_depth="advanced",
                include_answer=True,
            )
        except Exception as e:  # network / quota / auth
            return ToolResult(content=f"web_search failed: {e}", is_error=True)

        parts, sources = [], []
        if resp.get("answer"):
            parts.append(f"Summary: {resp['answer']}")
        for r in resp.get("results", []):
            title = r.get("title", "result")
            url = r.get("url", "")
            snippet = (r.get("content") or "").strip()
            parts.append(f"{title}: {snippet}")
            sources.append(ToolSource(title=title, locator=url))
        if not parts:
            return ToolResult(content="No results.", is_error=False)
        return ToolResult(content="\n\n".join(parts), sources=sources)
