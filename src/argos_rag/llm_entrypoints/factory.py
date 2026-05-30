"""
factory.py
----------
Resolve a backend name string into a ready-to-use LLMBackend instance.

Currently only `lmstudio` is implemented. `claude` and `gpt` raise
NotImplementedError so the orchestrator fails fast and loud rather than
silently falling back.
"""

from __future__ import annotations

from .base import LLMBackend
from .lmstudio import LMStudioBackend


def get_llm(name: str, **kwargs) -> LLMBackend:
    """Return a backend instance for *name*. Extra kwargs are forwarded to it.

    Args:
        name: One of "lmstudio", "claude", "gpt".
        kwargs: Backend-specific overrides (e.g. `model=`, `base_url=`).

    Raises:
        NotImplementedError: For backends that have not been wired up yet.
        ValueError:          For unknown backend names.
    """
    key = name.lower().strip()

    if key == "lmstudio":
        return LMStudioBackend(**kwargs)

    if key in {"claude", "gpt"}:
        raise NotImplementedError(
            f"LLM backend '{key}' is not implemented yet. "
            f"Use 'lmstudio' for now."
        )

    raise ValueError(
        f"Unknown LLM backend '{name}'. Expected one of: lmstudio, claude, gpt."
    )
