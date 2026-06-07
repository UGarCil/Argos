"""
chunk_filter.py
---------------
Per-chunk quality filter applied between `chunker.chunk_text()` and the
embedding step. Drops chunks that are almost certainly not prose so the
embedder and Chroma don't spend resources on content that would never make
a useful retrieval result.

Six rejection rules:
    (1) Many leader-dot runs       — high-confidence TOC residue
    (2) Low prose density          — alphabetic ratio is below threshold AND
                                     the chunk contains too few sentence-like
                                     patterns
    (3) Long unbroken letter run   — PDF extraction lost word boundaries
                                     ("Incorporatinglightweight...")
    (4) High reference-marker
        density                    — chunk reads like a bibliography list
                                     (DOIs, [N] markers, years, initials)
                                     even when the document-level
                                     strip_references missed the heading
    (5) Multiple ack/back-matter
        markers                    — acknowledgments, review statements,
                                     funding declarations, author contribs
    (6) High pipe-character
        density                    — markdown-table residue (chunks of
                                     "| | | environment | |" produced by
                                     marker on table-heavy pages)

Rule (1) fires on a single signal because real prose effectively never
produces several "....." runs. Rule (2) requires BOTH a low alphabetic ratio
AND few real sentences before dropping — that way math-heavy passages
(which have a lot of symbols but still contain "X is defined as. Then..."
sentences) survive. Rule (3) fires on a single signal because no legitimate
English/Latin compound exceeds ~28 characters; runs above the threshold are
diagnostic of mangled extraction, not real prose. Rule (4) is the defense
in depth for cases where text_filter.strip_references couldn't anchor on
the heading. Rule (5) uses a COUNT threshold (not density) because ack
markers are sparse — a real ack section has 3+ markers in any chunk; a
prose chunk mentioning funding once has 1 and survives. Rule (6) catches
the marker-output-table failure mode that no other rule flags (high
alphabetic ratio, real sentence punctuation outside the table fragment).
"""

from __future__ import annotations

import re

from .config import (
    ACK_MARKER_MIN_COUNT,
    MAX_LEADER_DOT_RUNS,
    MAX_WORD_LENGTH,
    MIN_ALPHABETIC_RATIO,
    MIN_SENTENCES,
    PIPE_CHAR_MAX_DENSITY,
    REF_MARKER_MAX_DENSITY,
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

# Unbroken alphabetic run. Hyphens / digits / whitespace / punctuation all
# count as word boundaries — only contiguous letters form a "run".
_LETTER_RUN_RE = re.compile(r"[A-Za-z]+")

# Reference-list fingerprints. Each alternative is a token strongly
# associated with bibliography content and rare in prose. The density of
# matches per 100 characters is what feeds Rule 4.
#
# Case-sensitive because casing IS the signal for several patterns
# (uppercase author initials, capitalised journal abbreviations). The few
# case-variants we want to catch (doi/DOI/Doi) are spelled out explicitly.
_REFERENCE_MARKERS_RE = re.compile(
    r"(?:"
    # ── strong publication-id signals ──────────────────────────────────
    r"\[\d+\]"                                  # citation bracket: [20]
    r"|[Dd][Oo][Ii]:\s*10\.\d+/"                # DOI prefix
    r"|\barXiv:\d{4}\.\d{4,5}"                  # arxiv id
    # ── year tokens ────────────────────────────────────────────────────
    r"|\((?:19|20)\d{2}[a-z]?\)"                # "(2020)" year in parens
    r"|\b(?:19|20)\d{2}[a-z]?\b"                # "2011" bare year
    # ── author / citation patterns ─────────────────────────────────────
    r"|\b[A-Z]\.\s*[A-Z]\."                     # "J. D." consecutive initials
    r"|\b[A-Z]\.\s+[A-Z][a-zA-Z]"               # "N. Azimi" initial + surname
    r"|\b[A-Z][a-zA-Z]{2,},\s*[A-Z]\."          # "Sciortino, F." surname + initial
    # ── vol / page / article-number patterns ───────────────────────────
    r"|\b\d+\(\d+\):\s*\d+[-–]\d+\b"            # "20(1): 43-54"
    r"|\b\d+,\s*\d{2,}\b"                       # "92, 062807" or "12, 20765"
    # ── journal-abbreviation pair "Phys. Rev." / "Comput. Mech." / etc.
    # Each token is 2-5 lowercase letters after an uppercase, both ending
    # in periods. The {2,} lower bound excludes "Mr.", "Dr." style
    # honorifics; requiring BOTH tokens to end in periods excludes prose
    # like "Phys called". Rare in normal text, ubiquitous in references.
    r"|\b[A-Z][a-z]{2,5}\.\s+[A-Z][a-z]{1,5}\."
    r")"
)

# Acknowledgments / review-statement / funding-declaration fingerprints.
# Each alternative is a phrase strongly associated with a paper's back
# matter and uncommon in conceptual prose. Mostly case-insensitive (casing
# is incidental for English phrases), with one `(?-i:...)` block for the
# author-contribution pattern where uppercase initials ARE the signal.
_ACK_MARKERS_RE = re.compile(
    r"(?:"
    # ── the literal section title in any form ──────────────────────────
    r"\backnowledg(?:e?ments?)\b"
    # ── thanks / acknowledgments ───────────────────────────────────────
    r"|\bwe\s+(?:thank|wish\s+to\s+thank|want\s+to\s+thank|"
        r"gratefully\s+acknowledge|would\s+like\s+to\s+thank)\b"
    r"|\bspecial\s+thanks\b"
    r"|\bthank\s+(?:the\s+)?(?:editor|anonymous|reviewers?|referees?)"
    r"|\banonymous\s+(?:reviewers?|referees?)"
    # ── editorial / submission metadata ────────────────────────────────
    r"|\breview\s+statement\b"
    r"|\bedited\s+by\s+[A-Z]"
    r"|\breviewed\s+by\s+[A-Z]"
    # ── funding (broader funder list: military / energy / NASA / etc.) ─
    r"|\bsupported\s+by\s+(?:NSF|NIH|NSERC|EPSRC|AFOSR|ONR|DARPA|"
        r"DOE|NASA|USDA|EPA|ERC|MRC|JSPS|the\s+[A-Z]|grant)"
    r"|\bfunded\s+by\b"
    r"|\bgrant\s+(?:number\s+)?(?:no\.?\s+)?[A-Z0-9]"
    r"|\bfellowship\b"
    # ── grant-id formats common to military / energy / NIH-style awards
    # ── e.g. FA9550-18-1-0174, N00014-18-1-2865, DE-AC02-05CH11231,
    # ── R01-CA12345. (?-i:...) enforces case-sensitivity here even
    # though re.IGNORECASE is set at the outer level — without that guard,
    # the FA/DE/N prefixes would match lowercase words like "facility"
    # or "faced" and produce spurious matches.
    r"|(?-i:\b(?:FA|DE-|R\d{2}-?|N\d{4,})[A-Z0-9-]{3,}\b)"
    # ── declarations / availability ────────────────────────────────────
    r"|\bauthor\s+contributions?\b"
    r"|\bcompeting\s+interests?\b"
    r"|\bconflicts?\s+of\s+interest\b"
    r"|\bdata\s+availability\b"
    # ── author-contribution sentences ──────────────────────────────────
    # Initials (2-5 uppercase letters, optionally joined with " and ") at
    # sentence start, followed by a past-tense action verb. (?-i:...)
    # disables case-insensitivity inside so [A-Z]{2,5} matches only TRUE
    # uppercase — without this guard, IGNORECASE would let "and" match.
    r"|(?-i:(?:^|\.\s+|\n\s*)"
        r"[A-Z]{2,5}(?:\s+and\s+[A-Z]{2,5})*\s+"
        r"(?:designed|developed|performed|wrote|conceived|"
        r"analy[sz]ed|implemented|drafted|directed|supervised|"
        r"contributed|set\s+up|carried\s+out))"
    r")",
    re.IGNORECASE,
)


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


def longest_alphabetic_run(text: str) -> int:
    """Length of the longest contiguous run of letters in *text*.

    Hyphens, digits, punctuation, and whitespace are word boundaries —
    "agent-based" counts as runs of 5 and 5, not 11. This isolates the
    "lost word boundaries" failure mode without flagging long hyphenated
    compounds.
    """
    if not text:
        return 0
    runs = _LETTER_RUN_RE.findall(text)
    return max((len(r) for r in runs), default=0)


def reference_marker_density(text: str) -> float:
    """Bibliography-pattern matches per 100 characters.

    Prose typically scores < 0.5 (citations exist but are sparse). A clean
    reference list scores 2-4. The threshold for Rule 4 (in is_low_quality)
    falls between those — see REF_MARKER_MAX_DENSITY in config.py.
    """
    if not text:
        return 0.0
    return 100.0 * len(_REFERENCE_MARKERS_RE.findall(text)) / len(text)


def ack_marker_count(text: str) -> int:
    """Number of distinct acknowledgments/back-matter markers in *text*.

    Used as a count (not density) for Rule 5 because ack markers are sparse:
    a real ack section bunches 3+ markers regardless of length, while a
    conclusion paragraph mentioning funding once has only 1.
    """
    if not text:
        return 0
    return len(_ACK_MARKERS_RE.findall(text))


def pipe_char_density(text: str) -> float:
    """Percentage of characters that are the `|` symbol.

    Real prose has effectively 0%; even chunks with probability notation
    `P(A|B)` rarely exceed 1%. Markdown-table residue scores 3-10%. The
    threshold for Rule 6 sits between those (see config.PIPE_CHAR_MAX_DENSITY).
    """
    if not text:
        return 0.0
    return 100.0 * text.count("|") / len(text)


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

def is_low_quality(
    chunk: str,
    *,
    max_word_length:        int   | None = None,
    ref_marker_max_density: float | None = None,
    ack_marker_min_count:   int   | None = None,
    pipe_char_max_density:  float | None = None,
) -> bool:
    """True if *chunk* should be dropped before embedding.

    Args:
        chunk:                  The text being evaluated.
        max_word_length:        Override for the longest-run threshold.
                                None falls back to config.MAX_WORD_LENGTH.
                                Raise for biosequence-heavy corpora.
        ref_marker_max_density: Override for the reference-density threshold
                                (matches per 100 chars). None falls back to
                                config.REF_MARKER_MAX_DENSITY. Raise for
                                heavily citation-dense literature reviews.
        ack_marker_min_count:   Override for the acknowledgments-count
                                threshold. None falls back to
                                config.ACK_MARKER_MIN_COUNT. Raise (e.g. 5)
                                if the corpus discusses funding bodies and
                                anonymous review extensively in body text.
        pipe_char_max_density:  Override for the pipe-density threshold
                                (percent of `|` chars). None falls back to
                                config.PIPE_CHAR_MAX_DENSITY. Lower (e.g.
                                1.0) for corpora that rarely use math
                                conditional notation; raise for
                                pipe-heavy domains (some programming-paper
                                corpora).
    """
    if leader_dot_runs(chunk) >= MAX_LEADER_DOT_RUNS:
        return True
    if (alphabetic_ratio(chunk) < MIN_ALPHABETIC_RATIO
            and sentence_count(chunk) < MIN_SENTENCES):
        return True

    word_threshold = MAX_WORD_LENGTH if max_word_length is None else max_word_length
    if longest_alphabetic_run(chunk) > word_threshold:
        return True

    ref_threshold = (REF_MARKER_MAX_DENSITY
                     if ref_marker_max_density is None
                     else ref_marker_max_density)
    if reference_marker_density(chunk) > ref_threshold:
        return True

    ack_threshold = (ACK_MARKER_MIN_COUNT
                     if ack_marker_min_count is None
                     else ack_marker_min_count)
    if ack_marker_count(chunk) >= ack_threshold:
        return True

    pipe_threshold = (PIPE_CHAR_MAX_DENSITY
                      if pipe_char_max_density is None
                      else pipe_char_max_density)
    if pipe_char_density(chunk) > pipe_threshold:
        return True

    return False


def filter_chunks(
    chunks: list[str],
    *,
    max_word_length:        int   | None = None,
    ref_marker_max_density: float | None = None,
    ack_marker_min_count:   int   | None = None,
    pipe_char_max_density:  float | None = None,
) -> tuple[list[str], int]:
    """Apply is_low_quality() to each chunk; return (kept, dropped_count).

    Order of *kept* preserves the input order. The dropped chunks are
    discarded silently — the caller can decide whether to log a summary.
    All threshold overrides are forwarded to is_low_quality() unchanged.
    """
    kept:    list[str] = []
    dropped: int       = 0
    for c in chunks:
        if is_low_quality(
            c,
            max_word_length=max_word_length,
            ref_marker_max_density=ref_marker_max_density,
            ack_marker_min_count=ack_marker_min_count,
            pipe_char_max_density=pipe_char_max_density,
        ):
            dropped += 1
        else:
            kept.append(c)
    return kept, dropped
