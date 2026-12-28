"""OpenAI-compatible chat completions provider (DeepSeek by default)."""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv

from app.core.agent.state import LLMResult, ToolCall
from app.infra.http_client import HTTPClient
from app.infra.logger import get_logger

load_dotenv()

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_TIMEOUT = 60.0

logger = get_logger(__name__)


class OpenAICompatibleLLM:
    """Implements LLMProvider against an OpenAI-compatible /chat/completions API."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        extra_body: dict[str, Any] | None = None,
        client: HTTPClient | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.extra_body = dict(extra_body or {})
        self._client = client
        self._timeout = timeout

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResult:
        if not self.api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        payload.update(self.extra_body)
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": spec["name"],
                        "description": spec["description"],
                        "parameters": spec["parameters"],
                    },
                }
                for spec in tools
            ]

        owns_client = self._client is None
        client = self._client or HTTPClient(base_url=self.base_url, timeout=self._timeout)
        try:
            response = await client.post(
                "/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            data = response.json()
        finally:
            if owns_client:
                await client.aclose()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM returned no choices")
        message = choices[0].get("message") or {}
        return LLMResult(
            content=message.get("content") or "",
            tool_calls=[_parse_tool_call(item) for item in (message.get("tool_calls") or [])],
        )


def _parse_tool_call(item: dict[str, Any]) -> ToolCall:
    function = item.get("function") or {}
    raw_arguments = function.get("arguments") or "{}"
    try:
        arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    except json.JSONDecodeError:
        logger.warning("invalid tool call arguments = [%s]", raw_arguments)
        arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    return ToolCall(name=function.get("name", ""), arguments=arguments)
