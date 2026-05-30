"""
text_filter.py
--------------
Document-level cleaning applied right after pdfplumber extraction, before
chunking. Cuts noise that we know we never want in the index:

    strip_references(text)   — drop everything from the last "References"
                                / "Bibliography" heading in the latter half
    strip_toc_lines(text)    — drop any line carrying a 5+ leader-dot run
                                (the canonical TOC "….. 31" pattern)

Both helpers are conservative: when the pattern doesn't match cleanly they
return the text unchanged. The combined entry point `clean_extracted_text()`
runs both in order and is what the ingestor calls.
"""

from __future__ import annotations

import re


# A "References" / "Bibliography" line on its own — typically with optional
# section numbering. Matched line-anchored (multiline) so we don't get false
# positives on inline mentions like "see references therein" mid-paragraph.
_REFS_HEADING_RE = re.compile(
    r"(?im)^[ \t]*"                       # leading whitespace only (no newlines)
    r"(?:\d+(?:\.\d+)*\s*\.?\s+)?"        # optional section number: "5." or "5.1 "
    r"(?:references|bibliography)"
    r"[ \t]*$",                           # trailing whitespace + line end
)

# Five or more consecutive dots. Real prose effectively never produces this;
# TOC leader dots (e.g. "4.1.5 DFO-TR.......... 36") always do.
_LEADER_DOTS_RE = re.compile(r"\.{5,}")


# ---------------------------------------------------------------------------
# Individual filters
# ---------------------------------------------------------------------------

def strip_references(text: str) -> tuple[str, bool]:
    """Cut everything from the last References/Bibliography heading.

    Restricts the search to the latter half of the document so a stray mention
    of "references" in an intro paragraph doesn't accidentally truncate the
    body. Returns (cleaned_text, did_cut).
    """
    if not text:
        return text, False

    midpoint   = len(text) // 2
    last_match = None
    for m in _REFS_HEADING_RE.finditer(text, pos=midpoint):
        last_match = m

    if last_match is None:
        return text, False

    return text[: last_match.start()].rstrip() + "\n", True


def strip_toc_lines(text: str) -> tuple[str, int]:
    """Drop any line containing a 5+ leader-dot run.

    We do this globally (not just in the first N%) because table-of-contents
    blocks in long surveys / theses can sit deep in the document, and the
    pattern is so specific that false positives are extremely rare.
    Returns (cleaned_text, lines_dropped).
    """
    if not text:
        return text, 0

    kept:    list[str] = []
    dropped: int       = 0
    for line in text.splitlines():
        if _LEADER_DOTS_RE.search(line):
            dropped += 1
        else:
            kept.append(line)

    return "\n".join(kept), dropped


# ---------------------------------------------------------------------------
# Combined entry point
# ---------------------------------------------------------------------------

def clean_extracted_text(
    text:    str,
    *,
    verbose: bool = False,
    name:    str  = "",
) -> str:
    """Apply both filters in sequence.

    Args:
        text:    Raw text from chunker.extract_text().
        verbose: Print one line per filter that actually did something.
        name:    Source identifier (typically the PDF filename) for log lines.
    """
    text, refs_cut = strip_references(text)
    if verbose and refs_cut:
        print(f"[text_filter] {name}: stripped References section onward")

    text, toc_dropped = strip_toc_lines(text)
    if verbose and toc_dropped:
        print(f"[text_filter] {name}: dropped {toc_dropped} TOC-pattern line(s)")

    return text
