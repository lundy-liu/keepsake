"""Node: call the LLM, parse the ReAct step, and enforce step/loop guards."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from langgraph.types import StreamWriter

from app.contracts import ReactEvent
from app.core.agent.state import GraphState, LLMProvider, ToolCall

DEFAULT_MAX_STEPS = 8
FALLBACK_ANSWER = "I'm not sure I can finish this right now. Could you say a bit more?"

_THOUGHT = re.compile(r"Thought:\s*(.+)", re.IGNORECASE)
_ACTION = re.compile(r"Action:\s*([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
_ACTION_INPUT = re.compile(r"Action Input:\s*(\{.*?\})", re.IGNORECASE | re.DOTALL)
_FINAL_ANSWER = re.compile(r"Final Answer:\s*(.*)", re.IGNORECASE | re.DOTALL)


def parse_react_output(content: str, tool_calls: list[ToolCall]) -> tuple[str, ToolCall | None, str]:
    """Return (thought, action, final_answer) from native tool calls or ReAct text."""
    if tool_calls:
        thought = _THOUGHT.search(content)
        return thought.group(1).strip() if thought else "", tool_calls[0], ""

    thought = _THOUGHT.search(content)
    action = _ACTION.search(content)
    action_input = _ACTION_INPUT.search(content)
    final = _FINAL_ANSWER.search(content)

    if action:
        try:
            arguments = json.loads(action_input.group(1)) if action_input else {}
        except json.JSONDecodeError:
            arguments = {}
        return thought.group(1).strip() if thought else "", ToolCall(action.group(1), arguments), ""

    answer = final.group(1).strip() if final else content.strip()
    return thought.group(1).strip() if thought else "", None, answer


def _duplicate_action(state: GraphState, action: ToolCall) -> bool:
    signature = (action.name, json.dumps(action.arguments, sort_keys=True, ensure_ascii=False))
    return any(
        (entry.get("action") is not None)
        and (entry["action"].name, json.dumps(entry["action"].arguments, sort_keys=True, ensure_ascii=False))
        == signature
        for entry in state["trace"][:-1]
    )


async def planner(
    state: GraphState,
    writer: StreamWriter,
    *,
    llm: LLMProvider,
    tools: list[dict[str, Any]],
    max_steps: int = DEFAULT_MAX_STEPS,
) -> dict[str, Any]:
    """Produce the next action or final answer, guarded by step budget and loop detection."""
    result = await llm.complete(state["messages"], tools)
    thought, action, answer = parse_react_output(result.content, result.tool_calls)
    if thought:
        writer(ReactEvent("response.reasoning_text.delta", {"delta": thought}))

    done = action is None
    if action is not None and (state["steps"] >= max_steps or _duplicate_action(state, action)):
        action = None
        answer = FALLBACK_ANSWER
        done = True

    return {
        "thought": thought,
        "action": action,
        "answer": answer,
        "done": done,
        "messages": state["messages"] + [{"role": "assistant", "content": result.content}],
        "trace": state["trace"] + [{"step": state["steps"], "thought": thought, "action": action}],
    }


def route_after_planner(state: GraphState) -> Literal["act", "respond"]:
    """Conditional edge: `respond` when done, otherwise `act`."""
    return "respond" if state.get("done") else "act"
