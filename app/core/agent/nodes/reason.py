"""Node: call the LLM to produce a Thought plus an Action or a Final Answer."""

from __future__ import annotations

import json
import re
from typing import Any

from langgraph.types import StreamWriter

from app.contracts import ReactEvent
from app.core.agent.state import GraphState, LLMProvider, ToolCall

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


async def reason(
    state: GraphState,
    writer: StreamWriter,
    *,
    llm: LLMProvider,
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    """Emit the Thought delta and record either the next Action or the Final Answer."""
    result = await llm.complete(state["messages"], tools)
    thought, action, answer = parse_react_output(result.content, result.tool_calls)

    if thought:
        writer(ReactEvent("response.reasoning_text.delta", {"delta": thought}))

    return {
        "thought": thought,
        "action": action,
        "answer": answer,
        "messages": state["messages"] + [{"role": "assistant", "content": result.content}],
        "trace": state["trace"] + [{"step": state["steps"], "thought": thought, "action": action}],
    }
