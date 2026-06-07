"""
config.py
---------
Single source of truth for RAG constants shared by the ingestor, the embedder,
the vector-store wrapper, and any future query-time agent.

Importing from here (rather than re-declaring the same constant in each module)
guarantees that:
  - the query agent embeds user questions with the SAME model the ingestor used
  - everyone looks up the same Chroma collection at the same path
  - tuning chunk size in one place propagates everywhere

These values are deliberately plain module-level constants — no env-var
indirection, no Pydantic, no YAML. If you need to override one for a one-off
experiment, pass it as a function argument (ingest() and load_embedder() both
accept overrides) rather than mutating the constant.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

# HuggingFace repo id. The query agent MUST use this same name so the
# query vector lands in the same embedding space as the indexed chunks.
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

# bge-m3's true context window. Setting it to anything smaller would silently
# truncate longer chunks at the model boundary, even if the chunker produced
# them — the chunker is the right place to control effective chunk size, not
# the tokenizer's max_length.
MODEL_MAX_LENGTH = 8192


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

# Default sliding-window settings used by chunker.chunk_text(). 512 tokens is
# a good retrieval default for bge-m3; 64 tokens of overlap preserves context
# across boundaries. Both are exposed as function args, so changing here only
# moves the default.
CHUNK_SIZE_TOKENS    = 512
CHUNK_OVERLAP_TOKENS = 64


# ---------------------------------------------------------------------------
# Embedding batch
# ---------------------------------------------------------------------------

# Chunks per forward pass. 16 is conservative; raise on a GPU with headroom.
BATCH_SIZE = 16


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

# Project-root location so any script (ingestor, query agent, ad-hoc analysis)
# can open it with the same relative path. Cosine space matches bge-m3's
# training objective.
CHROMA_DB_PATH         = "./chroma_db"
CHROMA_COLLECTION_NAME = "papers"


# ---------------------------------------------------------------------------
# Quality filter (chunk_filter.py)
# ---------------------------------------------------------------------------

# >= this many runs of 5+ consecutive dots in a chunk → drop on TOC suspicion.
# Single signal is enough because real prose effectively never produces "....."
# multiple times.
MAX_LEADER_DOT_RUNS = 3

# Combined low-prose filter: chunk is dropped when BOTH conditions hold —
# (alphabetic_ratio < MIN_ALPHABETIC_RATIO) AND (sentence_count < MIN_SENTENCES).
# Requiring both keeps math-heavy prose alive (lots of symbols, but still has
# real sentences) while culling references / dense tables / index pages.
MIN_ALPHABETIC_RATIO = 0.5
MIN_SENTENCES        = 2

# Longest unbroken alphabetic run allowed in a chunk. Catches PDF-extraction
# pathologies where word boundaries are lost ("Incorporatinglightweight..."),
# which the other rules don't detect (high alphabetic ratio, real sentence
# punctuation elsewhere in the chunk). The longest legitimate English/Latin
# compounds top out around 28 characters; 30 is a safe default. Override
# per-Argos-instance via the `max_word_length` kwarg for corpora with raw
# biosequences (proteins, DNA), where runs of 50+ residues are normal.
MAX_WORD_LENGTH = 30

# Reference-marker density (matches per 100 characters) above which a chunk
# is treated as a reference-list residue and dropped. The pattern counts
# citation brackets ([20]), DOIs (10.XXXX/...), four-digit years (1972-2099),
# vol(issue): page-range tokens, and consecutive author-initial pairs
# (J. D.). Real prose almost always scores well under 1; a typical reference
# list scores 2-4. Override per-Argos-instance via `ref_marker_max_density`
# when ingesting heavily citation-dense literature reviews where this would
# false-positive on the body text.
REF_MARKER_MAX_DENSITY = 1.5

# Acknowledgments / review-statement markers a chunk may contain before it
# is treated as back-matter and dropped. Rule 5 uses a count threshold
# (not density) because ack markers are sparse: a typical ack section has
# 3-7 distinct markers regardless of length, while a real prose chunk
# mentioning funding briefly has only 1. Threshold of 3 catches the canonical
# "we thank ... supported by ... reviewed by ..." pattern without
# false-positiving on a single-marker mention in a conclusion. Override via
# `ack_marker_min_count` for corpora where back-matter style overlaps with
# prose more than usual.
ACK_MARKER_MIN_COUNT = 3

# Pipe-character density (matches per 100 characters) above which a chunk is
# treated as markdown-table residue and dropped. Marker (and occasionally
# pdfplumber) re-emits multi-column or table-heavy PDF regions as markdown
# tables full of `|` separators; chunked across the table, the result is
# noise. Real prose has effectively zero pipes; even chunks containing
# probability notation like `P(A|B)` rarely exceed 1.0. Threshold 2.0 leaves
# headroom for the latter while reliably catching mangled tables.
PIPE_CHAR_MAX_DENSITY = 2.0
