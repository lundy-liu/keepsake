"""Tool registry: publish JSON specs to the LLM and dispatch calls safely."""

from __future__ import annotations

from typing import Any

from app.core.tools.base import BaseTool, ToolResult
from app.core.tools.basic_tools.web_search import WebSearchTool
from app.infra.logger import get_logger

logger = get_logger(__name__)

_TYPE_CHECKS: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


class ToolRegistry:
    """Implements `app.core.agent.state.ToolRegistry`."""

    def __init__(self, tools: list[BaseTool] | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool
        logger.info("tool registered = [%s]", tool.name)

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec for tool in self._tools.values()]

    async def dispatch(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Return a ToolResult; errors become observations so the LLM can recover."""
        tool = self._tools.get(name)
        if tool is None:
            message = f"Error: unknown tool '{name}'. Available: {', '.join(self._tools) or 'none'}"
            return ToolResult(ok=False, content=message, error=message)

        args = arguments or {}
        try:
            self._validate(args, tool.parameters)
            result = await tool.run(**args)
            if isinstance(result, ToolResult):
                return result
            return ToolResult(ok=True, content=result)
        except Exception as exc:
            logger.exception("tool dispatch failed = [%s]", name)
            message = f"Error: {type(exc).__name__}: {exc}"
            return ToolResult(ok=False, content=message, error=message)

    @staticmethod
    def _validate(arguments: dict[str, Any], schema: dict[str, Any]) -> None:
        required = set(schema.get("required", []))
        missing = required - set(arguments)
        if missing:
            raise ValueError(f"missing required arguments: {', '.join(sorted(missing))}")

        properties: dict[str, dict[str, Any]] = schema.get("properties", {})
        unknown = set(arguments) - set(properties)
        if unknown:
            raise ValueError(f"unknown arguments: {', '.join(sorted(unknown))}")

        for key, value in arguments.items():
            expected = properties.get(key, {}).get("type")
            checker = _TYPE_CHECKS.get(expected) if expected else None
            if checker is None:
                continue
            if expected == "integer" and isinstance(value, bool):
                raise TypeError(f"argument '{key}' must be integer")
            if not isinstance(value, checker):
                raise TypeError(f"argument '{key}' must be {expected}")


def default_registry() -> ToolRegistry:
    """Registry with the built-in business tools."""
    return ToolRegistry([WebSearchTool()])
