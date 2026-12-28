"""Node: publish the tool observation and feed it back into the LLM messages."""

from __future__ import annotations

from typing import Any

from langgraph.types import StreamWriter

from app.contracts import ReactEvent
from app.core.agent.state import GraphState


async def observe(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
    """Emit the observation event, append it to messages, and advance the step count."""
    result = state["observation"]
    payload: dict[str, Any] = {"output": result.content, "ok": result.ok}
    if result.data is not None:
        payload["data"] = result.data
    if result.error is not None:
        payload["error"] = result.error
    writer(ReactEvent("response.react.observation", payload))
    return {
        "messages": state["messages"] + [{"role": "user", "content": f"Observation: {result.content}"}],
        "steps": state["steps"] + 1,
        "action": None,
        "observation": None,
    }
