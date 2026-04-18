from __future__ import annotations

import warnings
from typing import Dict, List

try:
    from ddgs import DDGS
except Exception:  # noqa: BLE001
    from duckduckgo_search import DDGS


warnings.filterwarnings(
    "ignore",
    message=r"This package \(`duckduckgo_search`\) has been renamed to `ddgs`!.*",
    category=RuntimeWarning,
)


class WebSearchTool:
    def __init__(self, timeout_seconds: int = 20) -> None:
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
        if not query.strip():
            return []

        results: List[Dict[str, str]] = []
        try:
            with DDGS(timeout=self.timeout_seconds) as ddgs:
                for item in ddgs.text(query, max_results=max_results):
                    url = item.get("href") or item.get("url") or ""
                    title = item.get("title") or "Untitled"
                    snippet = item.get("body") or item.get("snippet") or ""
                    if url:
                        results.append(
                            {
                                "title": title,
                                "url": url,
                                "snippet": snippet,
                            }
                        )
        except Exception:  # noqa: BLE001
            return []

        return results
