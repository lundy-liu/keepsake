"""Node: enforce step budget and detect repeated actions before calling a tool."""

from __future__ import annotations

import json
from typing import Any, Literal

from app.core.agent.state import GraphState

DEFAULT_MAX_STEPS = 8
FALLBACK_ANSWER = "I'm not sure I can finish this right now. Could you say a bit more?"


def _duplicate_action(state: GraphState) -> bool:
    action = state.get("action")
    if action is None:
        return False
    signature = (action.name, json.dumps(action.arguments, sort_keys=True, ensure_ascii=False))
    return any(
        (entry.get("action") is not None)
        and (entry["action"].name, json.dumps(entry["action"].arguments, sort_keys=True, ensure_ascii=False))
        == signature
        for entry in state["trace"][:-1]
    )


async def guard(state: GraphState, *, max_steps: int = DEFAULT_MAX_STEPS) -> dict[str, Any]:
    """Stop the loop on final answers, step limits, or repeated identical tool calls."""
    if state.get("action") is None:
        return {"done": True}
    if state["steps"] >= max_steps or _duplicate_action(state):
        return {"action": None, "answer": FALLBACK_ANSWER, "done": True}
    return {}


def route_after_guard(state: GraphState) -> Literal["act", "respond"]:
    """Conditional edge: `respond` when done, otherwise `act`."""
    return "respond" if state.get("done") else "act"
