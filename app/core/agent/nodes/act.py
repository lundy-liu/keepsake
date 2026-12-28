"""Node: emit the tool call and dispatch it through the tool registry."""

from __future__ import annotations

from typing import Any

from langgraph.types import StreamWriter

from app.contracts import ReactEvent
from app.core.agent.state import GraphState, ToolRegistry


async def act(state: GraphState, writer: StreamWriter, *, tools: ToolRegistry) -> dict[str, Any]:
    """Run the planned action; tool errors are kept as observations for the LLM."""
    action = state["action"]
    if action is None:
        raise RuntimeError("act node requires state.action")

    writer(
        ReactEvent(
            "response.output_item.added",
            {"item": {"type": "function_call", "name": action.name, "arguments": action.arguments}},
        )
    )
    observation = await tools.dispatch(action.name, action.arguments)
    return {
        "observation": observation,
        "trace": state["trace"] + [{"step": state["steps"], "observation": observation.content}],
    }
