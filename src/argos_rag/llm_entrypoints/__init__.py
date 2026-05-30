"""
llm_entrypoints
---------------
Backend adapters for chat-style LLMs. Each backend exposes the same
`chat(messages, **kwargs) -> str` shape via a small Protocol, so callers
(agents, orchestrator) stay decoupled from any single provider.

Use `get_llm(name)` to obtain a backend instance by name.
"""

from .base import LLMBackend, Message
from .factory import get_llm

__all__ = ["LLMBackend", "Message", "get_llm"]
