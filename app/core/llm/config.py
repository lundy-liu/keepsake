"""Provider-agnostic LLM configuration loaded from the environment."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from app.infra.logger import get_logger

DEFAULT_PROVIDER = "deepseek"
DEFAULT_TIMEOUT = 60.0

# Known provider presets: (base_url, model, api_key_env, default extra_body)
PROVIDER_PRESETS: dict[str, tuple[str, str, str, dict[str, Any]]] = {
    "deepseek": (
        "https://api.deepseek.com",
        "deepseek-flash",
        "DEEPSEEK_API_KEY",
        {"thinking": {"type": "disabled"}},
    ),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini", "OPENAI_API_KEY", {}),
}

logger = get_logger(__name__)


def register_preset(
    name: str,
    *,
    base_url: str,
    model: str,
    api_key_env: str,
    extra_body: dict[str, Any] | None = None,
) -> None:
    """Register defaults for a custom provider so `LLMConfig.from_env` can resolve it."""
    PROVIDER_PRESETS[name.strip().lower()] = (base_url, model, api_key_env, dict(extra_body or {}))


@dataclass(frozen=True)
class LLMConfig:
    """Resolved settings for any LLM provider."""

    provider: str
    api_key: str
    base_url: str
    model: str
    timeout: float = DEFAULT_TIMEOUT
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        provider: str | None = None,
    ) -> LLMConfig:
        """Resolve provider defaults, then apply optional `LLM_*` overrides.

        Supported env vars:
            LLM_PROVIDER   provider key (default: deepseek)
            LLM_API_KEY    overrides the provider's default key env var
            LLM_BASE_URL   overrides the provider's default base URL
            LLM_MODEL      overrides the provider's default model
            LLM_TIMEOUT    request timeout in seconds
            LLM_EXTRA_BODY JSON object merged into the chat completions payload
        """
        source = os.environ if env is None else env
        name = (provider or source.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
        preset = PROVIDER_PRESETS.get(name)
        if preset is None:
            raise ValueError(f"Unknown LLM provider '{name}'. Known: {', '.join(sorted(PROVIDER_PRESETS))}")

        default_base_url, default_model, key_env, default_extra = preset
        api_key = source.get("LLM_API_KEY") or source.get(key_env, "")
        timeout = float(source.get("LLM_TIMEOUT", DEFAULT_TIMEOUT))
        extra_body = dict(default_extra)
        if source.get("LLM_EXTRA_BODY"):
            parsed = json.loads(source["LLM_EXTRA_BODY"])
            if not isinstance(parsed, dict):
                raise ValueError("LLM_EXTRA_BODY must be a JSON object")
            extra_body.update(parsed)
        logger.info("LLM config resolved = [provider=%s, model=%s]", name, source.get("LLM_MODEL") or default_model)
        return cls(
            provider=name,
            api_key=api_key,
            base_url=source.get("LLM_BASE_URL") or default_base_url,
            model=source.get("LLM_MODEL") or default_model,
            timeout=timeout,
            extra_body=extra_body,
        )
