"""
paper_store.py
--------------
Single shared PDF pool used by every search-engine downloader.

A paper found by both arxiv and semantic-scholar (or by two different
planner queries) collapses to one entry by a stable cross-engine
`paper_id` derived as: arxiv_id > doi > sha1(title).

Layout on disk:
    resources/
      pdfs/<paper_id>.pdf      # the only place PDFs live
      catalog.json             # paper_id -> bibliographic metadata + sightings
      manifest.jsonl           # append-only: one line per sighting

Outcome vocabulary (the `outcome` arg of note()):
    "downloaded"        — PDF just fetched into the pool on this sighting
    "already_in_store"  — paper was already in the pool from a prior sighting
    "failed"            — no PDF source worked on this sighting; not in pool
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal


Outcome = Literal["downloaded", "already_in_store", "failed"]


# ---------------------------------------------------------------------------
# Paper-ID derivation
# ---------------------------------------------------------------------------

_ARXIV_VERSION_RE = re.compile(r"v\d+$")
_SAFE_RE = re.compile(r"[^a-z0-9]+")


def _slug(s: str) -> str:
    return _SAFE_RE.sub("_", s.strip().lower()).strip("_")


def _normalize_arxiv_id(arxiv_id: str) -> str:
    return _slug(_ARXIV_VERSION_RE.sub("", arxiv_id.strip().lower()))


def derive_paper_id(
    *,
    arxiv_id: str | None,
    doi:      str | None,
    title:    str | None,
) -> str:
    """Return a stable, cross-engine paper ID.

    Preference order is arxiv > doi > title-hash because arxiv IDs are the
    most precise cross-source key (both engines expose them), DOIs cover
    non-arxiv papers, and a title hash is the last resort.
    """
    if arxiv_id:
        return f"arxiv_{_normalize_arxiv_id(arxiv_id)}"
    if doi:
        return f"doi_{_slug(doi)}"
    if title:
        h = hashlib.sha1(title.strip().lower().encode("utf-8")).hexdigest()[:16]
        return f"title_{h}"
    raise ValueError("Cannot derive paper_id without arxiv_id, doi, or title")


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class PaperStore:
    """Shared dedup pool. Construct once per orchestrator run."""

    def __init__(self, root: str | os.PathLike):
        self.root          = Path(root)
        self.pdfs_dir      = self.root / "pdfs"
        self.catalog_path  = self.root / "catalog.json"
        self.manifest_path = self.root / "manifest.jsonl"

        self.pdfs_dir.mkdir(parents=True, exist_ok=True)
        self._catalog: dict[str, dict] = self._load_catalog()

    # ── public API ────────────────────────────────────────────────────────

    def has(self, paper_id: str) -> bool:
        """True if a downloaded PDF for *paper_id* is already on disk.

        Verifies the file exists, not just that the catalog mentions it —
        the catalog can be stale if PDFs were deleted by hand.
        """
        entry = self._catalog.get(paper_id)
        if not entry or not entry.get("in_store"):
            return False
        return (self.pdfs_dir / entry["pdf_filename"]).exists()

    def path_for(self, paper_id: str) -> Path:
        """Destination path a downloader should write to for *paper_id*."""
        return self.pdfs_dir / f"{paper_id}.pdf"

    def note(
        self,
        paper_id: str,
        bib:      dict,
        found_by: dict,
        outcome:  Outcome,
    ) -> None:
        """Record one sighting of *paper_id*.

        Args:
            paper_id: Stable ID from derive_paper_id().
            bib:      Bibliographic metadata (title, authors, year, doi,
                      arxiv_id, citation_count, ...). Only fills gaps on
                      existing entries — never overwrites known fields.
            found_by: {"engine": str, "prompt_idx": int, "query": str}.
            outcome:  See module docstring.
        """
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        in_store = outcome in ("downloaded", "already_in_store")

        entry = self._catalog.get(paper_id)
        if entry is None:
            entry = {
                "paper_id":       paper_id,
                **{k: v for k, v in bib.items() if v is not None},
                "pdf_filename":   f"{paper_id}.pdf" if in_store else None,
                "in_store":       in_store,
                "first_seen":     now,
                "first_seen_via": dict(found_by),
                "sightings":      [],
            }
            self._catalog[paper_id] = entry
        else:
            # Fill any missing bib fields from this sighting (don't clobber).
            for k, v in bib.items():
                if v is not None and entry.get(k) in (None, ""):
                    entry[k] = v
            # Promote to in_store if this sighting downloaded it.
            if in_store and not entry.get("in_store"):
                entry["in_store"]     = True
                entry["pdf_filename"] = f"{paper_id}.pdf"

        entry["sightings"].append({**found_by, "outcome": outcome, "timestamp": now})

        # Append manifest line and flush catalog atomically-enough for a
        # local single-writer workflow.
        self._append_manifest({
            "timestamp": now,
            "paper_id":  paper_id,
            **found_by,
            "outcome":   outcome,
        })
        self._flush_catalog()

    # ── internal ──────────────────────────────────────────────────────────

    def _load_catalog(self) -> dict:
        if not self.catalog_path.exists():
            return {}
        try:
            with open(self.catalog_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            # Corrupt catalog: better to start fresh than crash mid-run.
            return {}

    def _flush_catalog(self) -> None:
        with open(self.catalog_path, "w", encoding="utf-8") as f:
            json.dump(self._catalog, f, indent=2, ensure_ascii=False)

    def _append_manifest(self, entry: dict) -> None:
        with open(self.manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
