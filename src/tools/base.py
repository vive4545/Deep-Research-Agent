"""Uniform tool interface + registry.

A Tool is anything with a name, a description (the planner reads these to choose),
an `available` flag (so the agent degrades gracefully when a key/network is
missing), and a `run(query) -> ToolResult`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol


@dataclass
class ToolSource:
    title: str
    locator: str   # URL or doc-chunk id


@dataclass
class ToolResult:
    content: str
    sources: list[ToolSource] = field(default_factory=list)
    is_error: bool = False


class Tool(Protocol):
    name: str
    description: str
    available: bool

    def run(self, query: str) -> ToolResult: ...


def build_registry() -> dict[str, Tool]:
    """Construct the available tool set. Imported lazily so a missing optional
    dependency (e.g. tavily) only disables that one tool."""
    from .web_search import WebSearchTool
    from .vector_retrieve import VectorRetrieveTool
    from .read_document import ReadDocumentTool

    tools: list[Tool] = [
        VectorRetrieveTool(),
        WebSearchTool(),
        ReadDocumentTool(),
    ]
    return {t.name: t for t in tools}


def available_tools(registry: dict[str, Tool]) -> dict[str, Tool]:
    return {name: t for name, t in registry.items() if t.available}
