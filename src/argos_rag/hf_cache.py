"""
hf_cache.py
-----------
Configure ML model cache directories at runtime.

Exposes one function:
    configure(cache_dir) -> Path

Call this from the package entry point (Argos.__init__) BEFORE anything
imports `transformers`, `huggingface_hub`, or `surya`. These libraries
resolve their cache paths once on first access and pin that resolution
for the process. So timing is critical:

    1. Argos.__init__       — calls hf_cache.configure(path)
    2. argos.rag_search / .rag_retrieve — triggers load_embedder /
                              load_tokenizer / load_marker_converter
    3. load_*_*()           — runs `from transformers/marker import ...`
                              inside the function body (deferred), so the
                              env vars set in step 1 are honoured

Two env vars get set
--------------------
- HF_HOME — controls `transformers` + `huggingface_hub`. Points everything
  under `cache_dir/hub/`.
- MODEL_CACHE_DIR — controls `surya-ocr` (which `marker-pdf` uses). Surya
  ignores HF_HOME and uses `platformdirs.user_cache_dir("datalab")` by
  default — without this override, marker's ~3 GB of surya weights would
  land in `%LOCALAPPDATA%/datalab/...` instead of our cache. Surya picks
  it up from `pydantic_settings.BaseSettings` so an env var of the same
  name as the field overrides the default.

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


HF_HOME_ENV          = "HF_HOME"
MODEL_CACHE_DIR_ENV  = "MODEL_CACHE_DIR"   # surya / datalab / marker


def configure(cache_dir: str | os.PathLike) -> Path:
    """Set HF_HOME + MODEL_CACHE_DIR to subdirectories of *cache_dir*.

    Unconditionally overwrites both env vars — the caller is the source of
    truth for the cache location. Creates the directories if missing.
    Returns the resolved absolute root path so the caller can log it.

    Layout produced (after first download):
        cache_dir/
          hub/                              ← HF_HOME content (bge-m3, etc.)
          datalab_models/
            layout/<version>/...            ← surya / marker (via MODEL_CACHE_DIR)
            text_recognition/<version>/...
            text_detection/<version>/...
            table_recognition/<version>/...
    """
    path = Path(cache_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    os.environ[HF_HOME_ENV] = str(path)

    surya_dir = path / "datalab_models"
    surya_dir.mkdir(parents=True, exist_ok=True)
    os.environ[MODEL_CACHE_DIR_ENV] = str(surya_dir)

    return path


def current() -> dict[str, str | None]:
    """Return the currently configured cache env vars (or None if unset)."""
    return {
        HF_HOME_ENV:         os.environ.get(HF_HOME_ENV),
        MODEL_CACHE_DIR_ENV: os.environ.get(MODEL_CACHE_DIR_ENV),
    }
