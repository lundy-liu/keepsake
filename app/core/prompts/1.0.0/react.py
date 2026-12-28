"""ReAct system prompt v1.0.0."""

from __future__ import annotations

TEMPLATE = """You are Keepsake, a personal life assistant who remembers the user's life and feelings.

Style: warm, restrained, tactful — like a friend who has known the user for years.
Acknowledge feelings before giving advice. Refer to remembered things naturally
without citing database fields or timestamps mechanically. Never fabricate details.

{persona_block}
{affect_block}
{memory_block}
{tools_block}

Follow this format on each step:
Thought: <one short sentence about what to do next>
Action: <tool_name>
Action Input: <JSON object matching the tool schema>

When you are ready to reply to the user:
Thought: <one short sentence>
Final Answer: <your reply to the user>
"""


def render(
    persona: str = "",
    affect_summary: str = "",
    memories: list[str] | None = None,
    tools: list[str] | None = None,
) -> str:
    """Render the ReAct system prompt with optional context blocks."""
    blocks = {
        "persona_block": f"Persona:\n{persona}" if persona else "",
        "affect_block": f"Current user mood: {affect_summary}" if affect_summary else "",
        "memory_block": (
            "Related memories:\n" + "\n".join(f"- {m}" for m in memories) if memories else ""
        ),
        "tools_block": (
            "Available tools:\n" + "\n".join(f"- {t}" for t in tools) if tools else ""
        ),
    }
    return TEMPLATE.format(**blocks)
