"""Shared state and minimal service protocols for the LangGraph ReAct graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, TypedDict, runtime_checkable

from app.contracts import ChatContext
from app.core.tools.base import ToolResult


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResult:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class ContextBundle:
    """Context fetched outside the graph and fed into load_context."""

    system_prompt: str
    recent_turns: list[dict[str, object]] = field(default_factory=list)
    relevant_memories: list[str] = field(default_factory=list)
    affect_summary: str = ""


class LLMProvider(Protocol):
    """Async LLM endpoint used by the planner node."""

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResult: ...


@runtime_checkable
class ToolRegistry(Protocol):
    """Tool dispatcher used by the act node."""

    def specs(self) -> list[dict[str, Any]]: ...

    async def dispatch(self, name: str, arguments: dict[str, Any]) -> ToolResult: ...


class GraphState(TypedDict, total=False):
    """State threaded through the graph; each node returns a partial update."""

    ctx: ChatContext
    context: ContextBundle
    messages: list[dict[str, Any]]
    thought: str
    action: ToolCall | None
    observation: ToolResult
    answer: str
    steps: int
    done: bool
    trace: list[dict[str, Any]]
