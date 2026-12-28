"""Base contract for business tools exposed to the ReAct agent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolResult:
    """Uniform result envelope returned by tools and the registry.

    `content` is the compact text observation fed to the LLM; `data` carries
    optional structured business data for the application layer and is not
    included in the prompt.
    """

    ok: bool
    content: str
    data: Any = None
    error: str | None = None


class BaseTool(ABC):
    """A tool with a JSON Schema spec and an async `run` entry point."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema object

    @property
    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    @abstractmethod
    async def run(self, **kwargs: Any) -> ToolResult | str:
        """Execute the tool and return a ToolResult (or plain text shorthand)."""
