"""Factory for constructing an LLMProvider without vendor coupling at call sites."""

from __future__ import annotations

from collections.abc import Callable

from app.core.agent.state import LLMProvider
from app.core.llm.config import LLMConfig, register_preset
from app.core.llm.openai_compatible import OpenAICompatibleLLM

ProviderFactory = Callable[[LLMConfig], LLMProvider]


def _openai_compatible(config: LLMConfig) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        config.api_key,
        base_url=config.base_url,
        model=config.model,
        timeout=config.timeout,
        extra_body=config.extra_body,
    )


_PROVIDERS: dict[str, ProviderFactory] = {
    "deepseek": _openai_compatible,
    "openai": _openai_compatible,
}


def register_provider(
    name: str,
    factory: ProviderFactory,
    *,
    preset: dict[str, str] | None = None,
) -> None:
    """Register a new provider implementation, e.g. for a custom SDK.

    Pass `preset` (base_url, model, api_key_env) to allow selecting it via
    `LLM_PROVIDER` with environment-based defaults.
    """
    key = name.strip().lower()
    _PROVIDERS[key] = factory
    if preset is not None:
        register_preset(key, **preset)


def create_llm(config: LLMConfig | None = None) -> LLMProvider:
    """Build the LLMProvider selected by config (or by environment variables)."""
    resolved = config or LLMConfig.from_env()
    factory = _PROVIDERS.get(resolved.provider)
    if factory is None:
        raise ValueError(f"Unsupported LLM provider '{resolved.provider}'. Known: {', '.join(sorted(_PROVIDERS))}")
    return factory(resolved)
