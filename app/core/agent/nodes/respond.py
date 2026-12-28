"""Node: stream the final answer as output_text.delta events."""

from __future__ import annotations

from typing import Any

from langgraph.types import StreamWriter

from app.contracts import ReactEvent
from app.core.agent.state import GraphState

DEFAULT_CHUNK_SIZE = 8


async def respond(
    state: GraphState,
    writer: StreamWriter,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Emit answer deltas in chunks and mark the graph as finished."""
    text = state["answer"]
    for start in range(0, len(text), chunk_size):
        writer(ReactEvent("response.output_text.delta", {"delta": text[start : start + chunk_size]}))
    return {
        "messages": state["messages"] + [{"role": "assistant", "content": text}],
        "done": True,
    }
