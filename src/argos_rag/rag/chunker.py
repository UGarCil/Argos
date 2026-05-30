"""
chunker.py
----------
PDF text extraction + sliding-window token chunking.

Two pure functions, no state:
    extract_text(pdf_path) -> str
    chunk_text(text, tokenizer, chunk_size, overlap) -> list[str]

The tokenizer is supplied by the caller (loaded once by embedder.load_embedder())
so that the chunk boundary corresponds to exactly `chunk_size` tokens *of the
embedding model*, not some unrelated tokenizer's idea of what a token is.

Dependencies:
    pip install pdfplumber transformers
"""

from __future__ import annotations

import pdfplumber


# ---------------------------------------------------------------------------
# Step 1 — PDF text extraction
# ---------------------------------------------------------------------------

def extract_text(pdf_path: str) -> str:
    """Concatenate all text from *pdf_path* using pdfplumber.

    Pages are joined with double newlines to preserve paragraph boundaries.
    Pages that return None or empty from pdfplumber are silently skipped —
    common for figure-only pages.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        The full document text as a single string.

    Raises:
        ValueError: If the entire PDF yields no extractable text (likely a
                    scanned image with no text layer). The caller should
                    log and skip such files.
    """
    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)

    if not pages:
        raise ValueError(f"No extractable text found in: {pdf_path}")

    return "\n\n".join(pages)


# ---------------------------------------------------------------------------
# Step 2 — Tokenisation + sliding-window chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text:       str,
    tokenizer,
    chunk_size: int,
    overlap:    int,
) -> list[str]:
    """Split *text* into overlapping token windows of up to *chunk_size* tokens.

    Algorithm:
        1. Encode the full text into a flat token-id sequence WITHOUT special
           tokens (those will be added by the model later when it sees a chunk).
        2. Slide a window of `chunk_size` ids across the sequence, advancing
           by `chunk_size - overlap` each step.
        3. Decode each window back to a string with special tokens stripped.

    Edge cases:
        - If the document has fewer than `chunk_size` tokens, it becomes one
          chunk. No padding.
        - The final window can be shorter than `chunk_size` (and shorter than
          `overlap`); we keep it because tail chunks often contain conclusions
          and references.

    Args:
        text:       Raw document text from extract_text().
        tokenizer:  A HuggingFace tokenizer (must match the embedding model).
        chunk_size: Target tokens per chunk (e.g. 512 for bge-m3 defaults).
        overlap:    Tokens of context carried between adjacent chunks.

    Returns:
        Ordered list of chunk strings, ready to embed.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size; "
            f"got overlap={overlap}, chunk_size={chunk_size}"
        )

    token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if not token_ids:
        return []

    step = chunk_size - overlap
    windows: list[list[int]] = []
    start = 0
    while start < len(token_ids):
        end = min(start + chunk_size, len(token_ids))
        windows.append(token_ids[start:end])
        if end == len(token_ids):
            break
        start += step

    chunks = [tokenizer.decode(w, skip_special_tokens=True).strip() for w in windows]
    # Drop windows that decoded to nothing meaningful (rare but possible at the
    # tail end if the tokens were all special / whitespace).
    return [c for c in chunks if c]
