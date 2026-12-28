"""LangGraph ReAct graph definition and compilation.

Topology:
    START -> load_context -> planner --(act)--> act -> observe -> planner
                                     --(respond)--> respond -> END
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import StreamWriter

from app.core.agent.nodes import act, load_context, observe, planner, respond, route_after_planner
from app.core.agent.state import GraphState, LLMProvider, ToolRegistry

DEFAULT_MAX_STEPS = 8
DEFAULT_CHUNK_SIZE = 8


def build_react_graph(
    llm: LLMProvider,
    tools: ToolRegistry,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
):
    """Compile the LangGraph state graph with the injected LLM and tools."""

    async def planner_node(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
        return await planner(state, writer, llm=llm, tools=tools.specs(), max_steps=max_steps)

    async def act_node(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
        return await act(state, writer, tools=tools)

    async def observe_node(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
        return await observe(state, writer)

    async def respond_node(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
        return await respond(state, writer, chunk_size=chunk_size)

    builder = StateGraph(GraphState)
    builder.add_node("load_context", load_context)
    builder.add_node("planner", planner_node)
    builder.add_node("act", act_node)
    builder.add_node("observe", observe_node)
    builder.add_node("respond", respond_node)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "planner")
    builder.add_conditional_edges("planner", route_after_planner, {"act": "act", "respond": "respond"})
    builder.add_edge("act", "observe")
    builder.add_edge("observe", "planner")
    builder.add_edge("respond", END)
    return builder.compile()
