"""Shared state and minimal service protocols for the LangGraph ReAct graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, TypedDict

from app.contracts import ChatContext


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
    """Async LLM endpoint used by the reason node."""

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResult: ...


class ToolRegistry(Protocol):
    """Tool dispatcher used by the act node."""

    def specs(self) -> list[dict[str, Any]]: ...

    async def dispatch(self, name: str, arguments: dict[str, Any]) -> str: ...


class GraphState(TypedDict, total=False):
    """State threaded through the graph; each node returns a partial update."""

    ctx: ChatContext
    context: ContextBundle
    messages: list[dict[str, Any]]
    thought: str
    action: ToolCall | None
    observation: str
    answer: str
    steps: int
    done: bool
    trace: list[dict[str, Any]]
