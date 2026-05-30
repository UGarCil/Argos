"""
base.py
-------
Shared types for the LLM backend interface.

All backends accept a list of `Message` dicts (OpenAI-style: role + content)
and return the assistant's reply as a plain string. This keeps the agent
code provider-agnostic — swapping `lmstudio` for `claude` or `gpt` is a
single string change in main.py.
"""

from __future__ import annotations

from typing import Protocol, TypedDict, Literal


class Message(TypedDict):
    """One turn in a chat exchange."""
    role: Literal["system", "user", "assistant"]
    content: str


class LLMBackend(Protocol):
    """Uniform chat interface implemented by every backend in this package."""

    name: str

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> str:
        """Send *messages* to the backend and return the assistant reply text."""
        ...
