"""Versioned prompt loader.

Layout: app/core/prompts/<version>/<name>.py exposing either
`TEMPLATE: str` (with `{placeholder}` fields) or `render(**kwargs) -> str`.
"""

from __future__ import annotations

import re
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any

DEFAULT_VERSION = "1.0.0"
_PROMPTS_DIR = Path(__file__).parent
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class PromptNotFoundError(LookupError):
    """Raised when a versioned prompt module or its template is missing."""


@lru_cache(maxsize=32)
def _load_module(version: str, name: str) -> ModuleType:
    """Load `<version>/<name>.py` by path (version dirs like `1.0.0` are not valid packages)."""
    path = _PROMPTS_DIR / version / f"{name}.py"
    if not path.is_file():
        raise PromptNotFoundError(f"Prompt not found: {version}/{name}")
    module_name = f"keepsake_prompt_{version.replace('.', '_')}_{name}"
    spec = spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PromptNotFoundError(f"Unable to load prompt: {version}/{name}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_prompt(name: str, version: str = DEFAULT_VERSION) -> str:
    """Load the `TEMPLATE` string of a versioned prompt."""
    if not _VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid prompt version: {version!r}")
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid prompt name: {name!r}")

    template = getattr(_load_module(version, name), "TEMPLATE", None)
    if not isinstance(template, str):
        raise PromptNotFoundError(f"Prompt {version}/{name} has no TEMPLATE string")
    return template


def render_prompt(name: str, *, version: str = DEFAULT_VERSION, **variables: Any) -> str:
    """Render a prompt via its `render(**variables)` or `TEMPLATE.format(**variables)`."""
    if not _VERSION_RE.fullmatch(version):
        raise ValueError(f"Invalid prompt version: {version!r}")
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid prompt name: {name!r}")

    module = _load_module(version, name)
    render = getattr(module, "render", None)
    if callable(render):
        return str(render(**variables))
    return load_prompt(name, version=version).format(**variables)
