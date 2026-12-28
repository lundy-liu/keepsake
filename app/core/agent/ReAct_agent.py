"""ReAct agent runtime: implements ReActRunner on top of the compiled LangGraph."""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.contracts import ChatContext, ReactEvent, ReActRunner
from app.core.agent.context import ContextProvider, PromptContextProvider
from app.core.agent.graph import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_STEPS, build_react_graph
from app.core.agent.state import GraphState, LLMProvider, ToolRegistry


class ReActAgent:
    """One agent instance wired to an LLM, a tool registry and a context provider."""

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
        """Yield semantic events emitted by nodes through LangGraph's custom stream mode."""
        bundle = await self.context_provider.build(ctx)
        initial: GraphState = {
            "ctx": ctx,
            "context": bundle,
            "messages": [],
            "thought": "",
            "action": None,
            "observation": None,
            "answer": "",
            "steps": 0,
            "done": False,
            "trace": [],
        }
        async for event in self.graph.astream(initial, stream_mode="custom"):
            if isinstance(event, ReactEvent):
                yield event
