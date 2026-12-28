"""Node: assemble the initial LLM message list from the turn's context bundle."""

from __future__ import annotations

from typing import Any

from app.core.agent.state import GraphState


async def load_context(state: GraphState) -> dict[str, Any]:
    """Build the initial `messages` from persona, affect, memory and the current turn."""
    bundle = state["context"]
    parts = [bundle.system_prompt]
    if bundle.affect_summary:
        parts.append(f"Current user mood: {bundle.affect_summary}")
    if bundle.relevant_memories:
        parts.append("Related memories:\n" + "\n".join(f"- {m}" for m in bundle.relevant_memories))
    system = "\n\n".join(parts)

    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    messages.extend(bundle.recent_turns)
    messages.append({"role": "user", "content": state["ctx"].message})
    return {"messages": messages}
