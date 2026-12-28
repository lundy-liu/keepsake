"""Version controller: map an API version to a prompt version and enabled tools.

Version format: `x.x.x` (three numeric segments).
Tools under `app/core/tools/basic_tools` are available in every version;
additional version-scoped tools come from `tool_catalog` and are enabled per version.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from app.contracts import ChatContext, ReactEvent, ReActRunner
from app.core.agent.ReAct_agent import ReActAgent
from app.core.agent.context import ContextProvider, PromptContextProvider
from app.core.agent.graph import DEFAULT_CHUNK_SIZE, DEFAULT_MAX_STEPS
from app.core.agent.state import LLMProvider
from app.core.tools.base import BaseTool
from app.core.tools.registry import ToolRegistry
from app.infra.logger import get_logger

VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
DEFAULT_VERSION = "1.0.0"

logger = get_logger(__name__)


def validate_version(version: str) -> str:
    """Validate the `x.x.x` version format."""
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid version '{version}': expected x.x.x")
    return version


def discover_basic_tools() -> list[BaseTool]:
    """Instantiate every concrete BaseTool subclass defined under basic_tools."""
    import app.core.tools.basic_tools as pkg

    tools: list[BaseTool] = []
    seen: set[str] = set()
    for module_info in pkgutil.iter_modules(pkg.__path__):
        module = importlib.import_module(f"{pkg.__name__}.{module_info.name}")
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if obj is BaseTool or not issubclass(obj, BaseTool) or inspect.isabstract(obj):
                continue
            if obj.__module__ != module.__name__:
                continue
            tool = obj()
            if tool.name not in seen:
                seen.add(tool.name)
                tools.append(tool)
    return tools


@dataclass(frozen=True)
class VersionConfig:
    """Prompt version and extra version-scoped tool names for one API version."""

    version: str
    prompt_version: str
    tools: tuple[str, ...] = ()


@dataclass
class VersionController:
    """Resolve prompt version and tool registry for a requested API version."""

    configs: dict[str, VersionConfig] = field(default_factory=dict)
    basic_tools: list[BaseTool] = field(default_factory=discover_basic_tools)
    tool_catalog: dict[str, BaseTool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.configs:
            self.register(DEFAULT_VERSION)
        for config in self.configs.values():
            validate_version(config.version)
            validate_version(config.prompt_version)

    def register(
        self,
        version: str,
        *,
        prompt_version: str | None = None,
        tools: list[str] | None = None,
    ) -> None:
        """Register or update an API version and its prompt/tool selection."""
        validate_version(version)
        prompt = validate_version(prompt_version or version)
        self.configs[version] = VersionConfig(version=version, prompt_version=prompt, tools=tuple(tools or []))
        logger.info("version registered = [%s -> prompt %s, tools %s]", version, prompt, self.configs[version].tools)

    def resolve(self, version: str) -> VersionConfig:
        """Look up a version; unknown versions fail explicitly."""
        key = validate_version(version)
        config = self.configs.get(key)
        if config is None:
            raise ValueError(f"Unsupported version: {key}")
        return config

    def build_registry(self, version: str) -> ToolRegistry:
        """Build a registry with all basic tools plus the version's extra tools."""
        config = self.resolve(version)
        selected: dict[str, BaseTool] = {tool.name: tool for tool in self.basic_tools}
        for name in config.tools:
            if name in selected:
                continue
            tool = self.tool_catalog.get(name)
            if tool is None:
                raise ValueError(f"Unknown tool '{name}' configured for version {version}")
            selected[name] = tool
        return ToolRegistry(list(selected.values()))

    def build_context_provider(self, version: str, **kwargs: Any) -> ContextProvider:
        """Build a ContextProvider bound to the version's prompt version."""
        config = self.resolve(version)
        return PromptContextProvider(prompt_version=config.prompt_version, **kwargs)


class VersionedReActRunner:
    """Dispatch each turn to the ReActAgent configured for `ctx.version`."""

    def __init__(
        self,
        controller: VersionController,
        llm: LLMProvider,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.controller = controller
        self._agents: dict[str, ReActAgent] = {
            version: ReActAgent(
                llm,
                controller.build_registry(version),
                controller.build_context_provider(version),
                max_steps=max_steps,
                chunk_size=chunk_size,
            )
            for version in controller.configs
        }

    async def stream(self, ctx: ChatContext) -> AsyncIterator[ReactEvent]:
        config = self.controller.resolve(ctx.version)
        async for event in self._agents[config.version].stream(ctx):
            yield event


default_controller = VersionController()
