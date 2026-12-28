"""Context providers that select the versioned ReAct prompt for a turn."""

from __future__ import annotations

from typing import Protocol

from app.contracts import ChatContext
from app.core.agent.state import ContextBundle
from app.core.prompts.loader import DEFAULT_VERSION, render_prompt


class ContextProvider(Protocol):
    """Supplies persona, history, memory and affect context for a turn."""

    async def build(self, ctx: ChatContext) -> ContextBundle: ...


class PromptContextProvider:
    """Select the versioned ReAct prompt according to the request's version."""

    def __init__(
        self,
        *,
        persona: str = "",
        recent_turns: list[dict[str, object]] | None = None,
        relevant_memories: list[str] | None = None,
        affect_summary: str = "",
        tools: list[str] | None = None,
        prompt_version: str | None = None,
    ) -> None:
        self.prompt_version = prompt_version
        self.persona = persona
        self.recent_turns = recent_turns or []
        self.relevant_memories = relevant_memories or []
        self.affect_summary = affect_summary
        self.tools = tools or []

    async def build(self, ctx: ChatContext) -> ContextBundle:
        version = self.prompt_version or ctx.version or DEFAULT_VERSION
        system_prompt = render_prompt(
            "react",
            version=version,
            persona=self.persona,
            affect_summary=self.affect_summary,
            memories=self.relevant_memories,
            tools=self.tools,
        )
        return ContextBundle(
            system_prompt=system_prompt,
            recent_turns=self.recent_turns,
            relevant_memories=self.relevant_memories,
            affect_summary=self.affect_summary,
        )
