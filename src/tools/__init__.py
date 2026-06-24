"""Research tools. Each is a clean function behind a uniform Tool interface so
the orchestrator can route to any of them by name."""

from .base import Tool, ToolResult, ToolSource, build_registry

__all__ = ["Tool", "ToolResult", "ToolSource", "build_registry"]
