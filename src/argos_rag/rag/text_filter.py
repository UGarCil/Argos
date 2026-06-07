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


# Anchor for the bibliography section. Matches in two flavours:
#
#   Variant 1 — prose heading: "References" / "Bibliography" / etc. on its
#   own line, with all the formatting decorators we've seen in the wild:
#       * markdown headings produced by marker (`## References`)
#       * bold/italic emphasis (`**References**`, `__Bibliography__`)
#       * optional section number prefix ("5.", "5.1 ")
#       * alternative section titles ("Cited Literature", "Works Cited",
#         "Further Reading", "Notes and References")
#
#   Variant 2 — raw LaTeX commands that survived pylatexenc conversion of
#   the TeX-source pipeline (`\bibliography{...}`, `\begin{thebibliography}`).
#   These don't follow line-anchored prose conventions, so they're matched
#   without the ^/$ anchors.
#
# We deliberately stay line-anchored on variant 1 to avoid false positives
# on inline phrases like "see references therein" — that guard is what
# survived from the original implementation.
_REFS_HEADING_RE = re.compile(
    r"(?im)"
    r"(?:"
    # ── Variant 1: prose heading ────────────────────────────────────────
    r"^[ \t]*"                              # line start + leading whitespace
    r"(?:#{1,6}[ \t]+)?"                    # optional markdown heading "## "
    r"(?:\*{1,2}|_{1,2})?"                  # optional bold/italic open
    r"(?:\d+(?:\.\d+)*[ \t]*\.?[ \t]+)?"    # optional section number
    r"(?:references|bibliography|cited\s+literature|works\s+cited|"
        r"further\s+reading|notes\s+and\s+references)"
    r"(?:\*{1,2}|_{1,2})?"                  # optional bold/italic close
    r"[ \t]*$"                              # trailing whitespace + line end
    # ── Variant 2: TeX command residue ─────────────────────────────────
    r"|\\bibliography\{"
    r"|\\begin\{thebibliography\}"
    r")",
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
