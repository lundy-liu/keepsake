"""Node: publish the tool observation and feed it back into the LLM messages."""

from __future__ import annotations

from typing import Any

from langgraph.types import StreamWriter

from app.contracts import ReactEvent
from app.core.agent.state import GraphState


async def observe(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
    """Emit the observation event, append it to messages, and advance the step count."""
    writer(ReactEvent("response.react.observation", {"output": state["observation"]}))
    return {
        "messages": state["messages"] + [{"role": "user", "content": f"Observation: {state['observation']}"}],
        "steps": state["steps"] + 1,
        "action": None,
        "observation": "",
    }
