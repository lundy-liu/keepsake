"""Core contracts shared by the ReAct engine and its entry points.

These types describe the application's domain boundary and must not depend on
HTTP or SSE transport details.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, runtime_checkable


@dataclass(frozen=True)
class ChatContext:
    """Domain input for one assistant turn, independent of HTTP transport."""

    message: str
    message_id: str
    session_id: str
    version: str = "1.0.0"


class ReactEvent(NamedTuple):
    """A semantic content event yielded by a ReActRunner.

    `event` becomes both the SSE event name and `data.type`.
    """

    event: str
    data: dict[str, Any]


@runtime_checkable
class ReActRunner(Protocol):
    """Implement this protocol with the real ReActEngine; callers stay unchanged."""

    def stream(self, ctx: ChatContext) -> AsyncIterator[ReactEvent]: ...
