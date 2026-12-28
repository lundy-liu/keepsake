"""LangGraph ReAct graph wiring.

Topology:
    START -> load_context -> reason -> guard --(act)--> act -> observe -> reason
                                            --(respond)--> respond -> END
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import StreamWriter

from app.contracts import ChatContext, ReactEvent, ReActRunner
from app.core.agent.context import ContextProvider, PromptContextProvider
from app.core.agent.nodes import act, guard, load_context, observe, reason, respond, route_after_guard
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

    async def guard_node(state: GraphState) -> dict[str, Any]:
        return await guard(state, max_steps=max_steps)

    async def reason_node(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
        return await reason(state, writer, llm=llm, tools=tools.specs())

    async def act_node(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
        return await act(state, writer, tools=tools)

    async def observe_node(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
        return await observe(state, writer)

    async def respond_node(state: GraphState, writer: StreamWriter) -> dict[str, Any]:
        return await respond(state, writer, chunk_size=chunk_size)

    builder = StateGraph(GraphState)
    builder.add_node("load_context", load_context)
    builder.add_node("reason", reason_node)
    builder.add_node("guard", guard_node)
    builder.add_node("act", act_node)
    builder.add_node("observe", observe_node)
    builder.add_node("respond", respond_node)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "reason")
    builder.add_edge("reason", "guard")
    builder.add_conditional_edges("guard", route_after_guard, {"act": "act", "respond": "respond"})
    builder.add_edge("act", "observe")
    builder.add_edge("observe", "reason")
    builder.add_edge("respond", END)
    return builder.compile()


class ReActGraph:
    """Execute the compiled LangGraph and expose its custom events via ReActRunner."""

    def __init__(
        self,
        llm: LLMProvider,
        tools: ToolRegistry,
        context_provider: ContextProvider | None = None,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.context_provider = context_provider or PromptContextProvider()
        self.graph = build_react_graph(llm, tools, max_steps=max_steps, chunk_size=chunk_size)

    async def stream(self, ctx: ChatContext) -> AsyncIterator[ReactEvent]:
        """Yield ReactEvents emitted by nodes through LangGraph's custom stream mode."""
        bundle = await self.context_provider.build(ctx)
        initial: GraphState = {
            "ctx": ctx,
            "context": bundle,
            "messages": [],
            "thought": "",
            "action": None,
            "observation": "",
            "answer": "",
            "steps": 0,
            "done": False,
            "trace": [],
        }
        async for event in self.graph.astream(initial, stream_mode="custom"):
            if isinstance(event, ReactEvent):
                yield event
