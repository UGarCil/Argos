"""
chunk_filter.py
---------------
Per-chunk quality filter applied between `chunker.chunk_text()` and the
embedding step. Drops chunks that are almost certainly not prose so the
embedder and Chroma don't spend resources on content that would never make
a useful retrieval result.

Two rejection rules:
    (1) Many leader-dot runs   — high-confidence TOC residue
    (2) Low prose density      — alphabetic ratio is below threshold AND the
                                  chunk contains too few sentence-like patterns

Rule (1) fires on a single signal because real prose effectively never
produces several "....." runs. Rule (2) requires BOTH a low alphabetic ratio
AND few real sentences before dropping — that way math-heavy passages
(which have a lot of symbols but still contain "X is defined as. Then..."
sentences) survive.
"""

from __future__ import annotations

import re

from .config import (
    MAX_LEADER_DOT_RUNS,
    MIN_ALPHABETIC_RATIO,
    MIN_SENTENCES,
)


# Five or more consecutive dots: the canonical TOC leader signal.
_LEADER_DOTS_RE = re.compile(r"\.{5,}")

# A "real" sentence boundary: a lowercase letter, terminal punctuation,
# whitespace, an uppercase letter, then a lowercase letter. The leading
# `[a-z]` is the load-bearing piece — it excludes author initials in
# citations ("J. Doe", "K. Smith") where the char before the period is an
# uppercase letter rather than a lowercase one. Without that guard the
# references list looked sentence-rich and slipped past the low-prose rule.
_SENTENCE_RE = re.compile(r"[a-z][.!?]\s+[A-Z][a-z]")


# ---------------------------------------------------------------------------
# Quality signals
# ---------------------------------------------------------------------------

def alphabetic_ratio(text: str) -> float:
    """Fraction of characters that are letters. Prose typically >= 0.7."""
    if not text:
        return 0.0
    return sum(c.isalpha() for c in text) / len(text)


def leader_dot_runs(text: str) -> int:
    """How many separate runs of 5+ dots appear in *text*."""
    return len(_LEADER_DOTS_RE.findall(text))


def sentence_count(text: str) -> int:
    """How many ".<space>X<lowercase>" boundaries appear in *text*."""
    return len(_SENTENCE_RE.findall(text))


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

def is_low_quality(chunk: str) -> bool:
    """True if *chunk* should be dropped before embedding."""
    if leader_dot_runs(chunk) >= MAX_LEADER_DOT_RUNS:
        return True
    if (alphabetic_ratio(chunk) < MIN_ALPHABETIC_RATIO
            and sentence_count(chunk) < MIN_SENTENCES):
        return True
    return False


def filter_chunks(chunks: list[str]) -> tuple[list[str], int]:
    """Apply is_low_quality() to each chunk; return (kept, dropped_count).

    Order of *kept* preserves the input order. The dropped chunks are
    discarded silently — the caller can decide whether to log a summary.
    """
    kept:    list[str] = []
    dropped: int       = 0
    for c in chunks:
        if is_low_quality(c):
            dropped += 1
        else:
            kept.append(c)
    return kept, dropped
