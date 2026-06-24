"""read_document — fetch a URL and extract clean main-content text.

Lets the agent 'open' a specific source surfaced by web_search rather than
relying on snippets. Uses trafilatura for article extraction with a requests
fallback. Output is truncated to a char budget to control context cost."""

from __future__ import annotations

from .. import config
from .base import ToolResult, ToolSource


class ReadDocumentTool:
    name = "read_document"
    description = (
        "Fetch and read the full text of a specific web page given its URL. "
        "Use to dig into a promising source found via web_search. "
        "Input: a single http(s) URL."
    )

    @property
    def available(self) -> bool:
        return True  # only needs network at call time

    def run(self, query: str) -> ToolResult:
        url = query.strip()
        if not url.lower().startswith(("http://", "https://")):
            return ToolResult(
                content="read_document expects a single http(s) URL.",
                is_error=True,
            )

        text, title = self._extract(url)
        if not text:
            return ToolResult(content=f"Could not extract content from {url}.",
                              is_error=True)
        if len(text) > config.READ_DOC_MAX_CHARS:
            text = text[: config.READ_DOC_MAX_CHARS] + "\n…[truncated]"
        return ToolResult(
            content=text,
            sources=[ToolSource(title=title or url, locator=url)],
        )

    @staticmethod
    def _extract(url: str) -> tuple[str, str]:
        # Preferred: trafilatura (clean article extraction).
        try:
            import trafilatura

            downloaded = trafilatura.fetch_url(url)
            if downloaded:
                text = trafilatura.extract(downloaded, include_comments=False) or ""
                meta = trafilatura.extract_metadata(downloaded)
                title = getattr(meta, "title", "") if meta else ""
                if text:
                    return text, title or ""
        except Exception:
            pass

        # Fallback: requests + naive tag strip.
        try:
            import re
            import requests

            r = requests.get(url, timeout=15, headers={"User-Agent": "DRA/1.0"})
            r.raise_for_status()
            html = r.text
            html = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
            html = re.sub(r"<style.*?</style>", " ", html, flags=re.S | re.I)
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"\s+", " ", text).strip()
            return text, url
        except Exception:
            return "", ""
