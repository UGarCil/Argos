"""
embedder.py
-----------
BAAI/bge-m3 loader + batched embedding.

Public callables:
    load_embedder()   — loads tokenizer + model once, returns an Embedder bundle
    embed_chunks(...) — batched forward pass + mean pool + L2 normalise

Loading is intentionally separate from embedding so the orchestrator pays the
~570MB download cost / ~3 GB RAM cost exactly once per process, not per PDF.

HuggingFace cache safety
------------------------
`from transformers import ...` is deferred to inside the function bodies so
that `argos_rag.hf_cache.configure(...)` (called by `Argos.__init__`) has a
chance to set `HF_HOME` before the library resolves the cache path. If you
call these loaders directly without going through Argos, set `HF_HOME`
yourself first, or accept the HuggingFace default (`~/.cache/huggingface/`).

Dependencies:
    pip install transformers torch
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import (
    BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    MODEL_MAX_LENGTH,
)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

@dataclass
class Embedder:
    """Bundle of (tokenizer, model, device) returned by load_embedder().

    Returned as a single object so the caller can hand the bundle to both
    the chunker (which only needs the tokenizer) and embed_chunks (which
    needs all three) without juggling three loose variables.
    """
    tokenizer: object
    model:     object
    device:    str


def load_tokenizer(model_name: str = EMBEDDING_MODEL_NAME):
    """Load just the tokenizer for *model_name*.

    Significantly cheaper than `load_embedder()`: tokenizer files are tiny
    (a few MB), model weights are ~570MB. The ingestor uses this to chunk
    every PDF so it can compare chunk counts against the Chroma index
    before deciding whether to pay the model-load cost at all.
    """
    # Deferred import keeps transformers off the module-load path so that
    # `hf_cache.configure(...)` (called earlier by Argos.__init__) wins.
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_name)


def load_embedder(
    model_name: str = EMBEDDING_MODEL_NAME,
    tokenizer = None,
) -> Embedder:
    """Download (first run only) and load the full bge-m3 embedding stack.

    The `transformers` import is performed inside the function body so that
    HF_HOME (set by `argos_rag.hf_cache.configure(...)` during
    `Argos.__init__`) is honoured by the cache resolver. Calling this
    function directly without going through Argos still works — the cache
    just falls back to whatever HF_HOME you set yourself, or to the
    HuggingFace default (`~/.cache/huggingface/`) if you set nothing.

    Args:
        model_name: HuggingFace repo id. Defaults to config.EMBEDDING_MODEL_NAME
                    so the query side always picks the same one as ingestion.
        tokenizer:  Optional pre-loaded tokenizer (e.g. from load_tokenizer()).
                    Passing one avoids loading it twice in the common ingestor
                    flow where the tokenizer is already in memory.

    Returns:
        Embedder bundle. model is on `device` and in eval mode.
    """
    from transformers import AutoModel, AutoTokenizer

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    return Embedder(tokenizer=tokenizer, model=model, device=device)


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Attention-mask-weighted mean over the sequence dimension.

    Padding tokens (mask=0) must not contribute to the chunk vector. Without
    this weighting, padded short chunks would have their meaning diluted by
    `[PAD]` embeddings.
    """
    mask_expanded  = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    # Clamp avoids /0 in the (impossible-in-practice) all-padding row.
    sum_mask       = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


# ---------------------------------------------------------------------------
# Public embedding API
# ---------------------------------------------------------------------------

def embed_chunks(
    chunks:     list[str],
    embedder:   Embedder,
    batch_size: int = BATCH_SIZE,
) -> list[list[float]]:
    """Encode *chunks* into bge-m3 vectors (1024 floats each).

    Pipeline per batch:
        1. Tokenise with padding + truncation to MODEL_MAX_LENGTH. With the
           model's true max (8192), only chunks longer than that get clipped —
           normal chunk sizes (e.g. 512, 1024) pass through untouched.
        2. Forward pass under torch.no_grad().
        3. Mean-pool the last hidden state weighted by the attention mask.
        4. L2-normalise. bge-m3 is trained for cosine similarity, and
           unit-norm vectors make dot product == cosine, which is what
           ChromaDB will compute at query time.

    Args:
        chunks:     Pre-chunked strings from chunker.chunk_text().
        embedder:   Bundle from load_embedder().
        batch_size: Chunks per forward pass.

    Returns:
        Plain Python list of vectors, one per input chunk, same order.
    """
    if not chunks:
        return []

    tokenizer = embedder.tokenizer
    model     = embedder.model
    device    = embedder.device

    vectors: list[list[float]] = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MODEL_MAX_LENGTH,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            output = model(**encoded)

        pooled     = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
        normalised = F.normalize(pooled, p=2, dim=1)

        # .cpu() is a no-op on CPU and the only safe path off GPU.
        vectors.extend(normalised.cpu().tolist())

    return vectors
