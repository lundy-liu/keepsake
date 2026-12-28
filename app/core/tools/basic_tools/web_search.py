"""Tavily web search tool for the ReAct agent.

API reference: https://docs.tavily.com/documentation/api-reference/endpoint/search
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

from app.core.tools.base import BaseTool
from app.infra.http_client import HTTPClient
from app.infra.logger import get_logger

load_dotenv()

TAVILY_BASE_URL = "https://api.tavily.com"
DEFAULT_MAX_RESULTS = 5
DEFAULT_SEARCH_DEPTH = "basic"
CONTENT_LIMIT = 500

logger = get_logger(__name__)

TOOL_SPEC: dict[str, Any] = {
    "name": "web_search",
    "description": "Search the web via Tavily for current information and return cited snippets.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "default": DEFAULT_MAX_RESULTS,
            },
            "search_depth": {
                "type": "string",
                "enum": ["basic", "advanced", "fast", "ultra-fast"],
                "default": DEFAULT_SEARCH_DEPTH,
            },
            "topic": {
                "type": "string",
                "enum": ["general", "news", "finance"],
                "default": "general",
            },
            "time_range": {
                "type": "string",
                "enum": ["day", "week", "month", "year"],
            },
        },
        "required": ["query"],
    },
}


class WebSearchTool(BaseTool):
    """Async Tavily Search client that returns LLM-friendly formatted snippets."""

    name = TOOL_SPEC["name"]
    description = TOOL_SPEC["description"]
    parameters = TOOL_SPEC["parameters"]

    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: HTTPClient | None = None,
        base_url: str = TAVILY_BASE_URL,
    ) -> None:
        self.api_key = api_key or os.getenv("TAVILY_API_KEY", "")
        self._client = client
        self._base_url = base_url.rstrip("/")

    async def search(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_MAX_RESULTS,
        search_depth: str = DEFAULT_SEARCH_DEPTH,
        topic: str = "general",
        include_answer: bool = False,
        time_range: str | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> str:
        """Execute POST /search and format the results for the agent."""
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY is not set")

        payload: dict[str, Any] = {
            "query": query,
            "max_results": max_results,
            "search_depth": search_depth,
            "topic": topic,
            "include_answer": include_answer,
            "include_usage": True,
        }
        if time_range:
            payload["time_range"] = time_range
        if include_domains:
            payload["include_domains"] = include_domains
        if exclude_domains:
            payload["exclude_domains"] = exclude_domains

        headers = {"Authorization": f"Bearer {self.api_key}"}
        owns_client = self._client is None
        client = self._client or HTTPClient(base_url=self._base_url)
        try:
            response = await client.post("/search", json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        finally:
            if owns_client:
                await client.aclose()
        return self._format(data)

    async def run(self, **kwargs: Any) -> str:
        """BaseTool entry point delegating to `search`."""
        return await self.search(**kwargs)

    @staticmethod
    def _format(data: dict[str, Any]) -> str:
        results = data.get("results") or []
        if not isinstance(results, list) or not results:
            return "No results found."

        parts: list[str] = []
        if data.get("answer"):
            parts.append(f"Answer: {data['answer']}")
        for idx, item in enumerate(results, 1):
            content = (item.get("content") or "").strip()
            if len(content) > CONTENT_LIMIT:
                content = content[:CONTENT_LIMIT] + "..."
            parts.append(
                f"[{idx}] {item.get('title', '')}\n"
                f"URL: {item.get('url', '')}\n"
                f"{content}"
            )
        logger.info("web_search result = [%d results]", len(results))
        return "\n\n".join(parts)


async def web_search(query: str, **kwargs: Any) -> str:
    """Convenience entry point for direct tool invocation."""
    return await WebSearchTool().search(query, **kwargs)
