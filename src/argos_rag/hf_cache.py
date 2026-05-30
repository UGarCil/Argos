"""
hf_cache.py
-----------
Configure the HuggingFace cache directory at runtime.

Exposes one function:
    configure(cache_dir) -> Path

Call this from the package entry point (Argos.__init__) BEFORE anything
imports `transformers` or `huggingface_hub`. The library reads `HF_HOME`
once, on the first cache-resolving call, and caches that resolution for
the process. So timing is critical:

    1. Argos.__init__       — calls hf_cache.configure(path)
    2. argos.rag_search / .rag_retrieve — triggers load_embedder / load_tokenizer
    3. load_*_*()           — runs `from transformers import ...` inside
                              the function body (deferred), so the env var
                              set in step 1 is honoured

Why no import-time side effect
------------------------------
Earlier versions of this module set HF_HOME at import time so callers
didn't have to think about it. That made it impossible for an `Argos`
instance to honour a user-supplied path — the env var was already pinned
to a fixed location by the time Argos got constructed. Switching to an
explicit `configure()` call hands path control back to the entry point.
"""

from __future__ import annotations

import os
from pathlib import Path


HF_HOME_ENV = "HF_HOME"


def configure(cache_dir: str | os.PathLike) -> Path:
    """Set HF_HOME to *cache_dir* and create the directory if missing.

    Unconditionally overwrites HF_HOME — the caller is the source of truth
    for the cache location. Returns the resolved absolute Path so the
    caller can log it.
    """
    path = Path(cache_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    os.environ[HF_HOME_ENV] = str(path)
    return path


def current() -> str | None:
    """Return the currently configured HF_HOME, or None if unset."""
    return os.environ.get(HF_HOME_ENV)
