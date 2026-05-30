"""
lmstudio.py
-----------
LM Studio backend using its OpenAI-compatible REST endpoint.

Defaults assume the user is running LM Studio locally:
    Base URL: http://localhost:1234/v1
    Model:    gemma-3-27b-it-abliterated

Both can be overridden per-instance.

Dependencies:
    pip install requests
"""

from __future__ import annotations

import json
import requests

from .base import Message


DEFAULT_BASE_URL = "http://localhost:1234/v1"
# DEFAULT_MODEL    = "gemma-3-27b-it-abliterated"
DEFAULT_MODEL    = "google/gemma-4-e4b"
# DEFAULT_MODEL    = "google/gemma-4-31b"
DEFAULT_TIMEOUT  = 600  # local inference on a 27B model is not fast


class LMStudioBackend:
    """OpenAI-compatible chat client for a locally hosted LM Studio server."""

    name = "lmstudio"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.model    = model
        self.base_url = base_url.rstrip("/")
        self.timeout  = timeout

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> str:
        """POST to /chat/completions and return the assistant message content."""
        payload: dict = {
            "model":       self.model,
            "messages":    messages,
            "temperature": temperature,
            "stream":      False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        url = f"{self.base_url}/chat/completions"

        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"LM Studio request to {url} failed: {exc}. "
                f"Is LM Studio running and is the model '{self.model}' loaded?"
            ) from exc

        try:
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Unexpected response shape from LM Studio: {resp.text[:500]}"
            ) from exc
