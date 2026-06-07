"""
arxiv_browser_texsource_downloader.py
-------------------------------------
Selenium-driven peer engine that prefers arxiv's TeX *source* over the
rendered PDF.

Why
---
A colleague pointed out that arxiv distributes the LaTeX sources of most
papers at `https://arxiv.org/e-print/<arxiv_id>` (or via the "TeX Source"
link in the right-hand sidebar of any arxiv abstract page). The .tex
content is closer to what the author wrote than the rendered PDF:

  - no PDF-extraction noise (broken hyphenation, weird line breaks,
    leader-dot tables of contents)
  - structured references (BibTeX, easy to identify and strip)
  - clean paragraph boundaries

This engine fetches the .tar.gz (or single .gz) source, extracts it, finds
the file containing `\\documentclass`, converts it to plain text with
pylatexenc, and writes `resources/text/<paper_id>.txt`. The ingestor walks
that directory in addition to the existing `resources/pdfs/` and prefers
the text version when both are available for the same paper.

Strategy
--------
  1. Open Chrome with download prefs that:
       - send any file (PDF, tarball, gzip) to a per-run temp dir
       - suppress the built-in PDF viewer
  2. Navigate to the arxiv search results for the query and parse the
     `li.arxiv-result` items just like `arxiv_browser_downloader` does.
  3. For each result, after dedup against the shared PaperStore:
       - navigate to https://arxiv.org/e-print/<arxiv_id>
       - wait for the file to land in the temp dir
       - sniff whether it's a tarball or a single gzip-of-tex
       - extract, find the main .tex (file containing `\\documentclass`)
       - convert with pylatexenc
       - write the plain text into the store at text/<paper_id>.txt

Dependencies
------------
    pip install selenium pylatexenc
"""

from __future__ import annotations

import gzip
import io
import re
import shutil
import tarfile
import tempfile
import time
import urllib.parse
from pathlib import Path

from selenium import webdriver
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENGINE_NAME = "arxiv_browser_texsource"

ARXIV_SEARCH_URL = (
    "https://arxiv.org/search/?query={query}"
    "&searchtype=all&abstracts=show&order=-announced_date_first&size={size}"
)
ARXIV_EPRINT_URL = "https://arxiv.org/e-print/{arxiv_id}"

ALLOWED_PAGE_SIZES = (25, 50, 100, 200)

DOWNLOAD_TIMEOUT_SECONDS     = 90.0
SEARCH_READY_TIMEOUT_SECONDS = 30.0
INTER_DOWNLOAD_DELAY_SECONDS = 4.0

HEADLESS = True


# ---------------------------------------------------------------------------
# Driver helpers (mirror arxiv_browser_downloader but allow any file type)
# ---------------------------------------------------------------------------

_ARXIV_VERSION_RE = re.compile(r"v\d+$")


def _strip_arxiv_version(arxiv_id: str) -> str:
    return _ARXIV_VERSION_RE.sub("", arxiv_id.strip())


def _build_driver(download_dir: Path) -> webdriver.Chrome:
    """Chrome configured to auto-download whatever the e-print URL serves."""
    opts = webdriver.ChromeOptions()
    if HEADLESS:
        opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1400,1000")

    prefs = {
        "download.default_directory":         str(download_dir.resolve()),
        "download.prompt_for_download":       False,
        "download.directory_upgrade":         True,
        "plugins.always_open_pdf_externally": True,   # in case arxiv falls back to PDF
        "safebrowsing.enabled":               True,
    }
    opts.add_experimental_option("prefs", prefs)
    return webdriver.Chrome(options=opts)


def _wait_for_new_file(
    download_dir: Path,
    seen_before:  set[str],
    timeout:      float = DOWNLOAD_TIMEOUT_SECONDS,
) -> Path | None:
    """Block until any new fully-written file appears in *download_dir*.

    Unlike the PDF-only waiter in arxiv_browser_downloader, this one accepts
    any extension because arxiv's e-print endpoint may serve .tar.gz, .gz,
    or even .pdf depending on what the author uploaded.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        for entry in download_dir.iterdir():
            if entry.name in seen_before:
                continue
            if entry.suffix.lower() == ".crdownload":
                continue
            # Skip if a partial-download sibling still exists.
            if (download_dir / (entry.name + ".crdownload")).exists():
                continue
            size_a = entry.stat().st_size
            time.sleep(0.4)
            try:
                size_b = entry.stat().st_size
            except FileNotFoundError:
                continue
            if size_a == size_b and size_a > 0:
                return entry
        time.sleep(0.5)
    return None


# ---------------------------------------------------------------------------
# Search-result parsing (same as arxiv_browser_downloader)
# ---------------------------------------------------------------------------

def _round_page_size(n: int) -> int:
    for s in ALLOWED_PAGE_SIZES:
        if n <= s:
            return s
    return ALLOWED_PAGE_SIZES[-1]


def _parse_results(driver: webdriver.Chrome, num_papers: int) -> list[dict]:
    items = driver.find_elements(By.CSS_SELECTOR, "li.arxiv-result")
    parsed: list[dict] = []
    for item in items[:num_papers]:
        try:
            abs_link = item.find_element(By.CSS_SELECTOR, "p.list-title a")
        except WebDriverException:
            continue
        href = abs_link.get_attribute("href") or ""
        if "/abs/" not in href:
            continue
        arxiv_id_raw = href.split("/abs/", 1)[-1]
        arxiv_id     = _strip_arxiv_version(arxiv_id_raw)
        try:
            title_el = item.find_element(By.CSS_SELECTOR, "p.title")
            title    = " ".join(title_el.text.split())
        except WebDriverException:
            title = ""
        parsed.append({"arxiv_id": arxiv_id, "title": title})
    return parsed


# ---------------------------------------------------------------------------
# TeX source unpacking + conversion
# ---------------------------------------------------------------------------

# arxiv's e-print payload is either a tar.gz (multi-file paper) or a bare
# gzip of a single .tex (single-file paper). Sometimes it's just .pdf (when
# no source was uploaded). We sniff with magic bytes.
_GZIP_MAGIC = b"\x1f\x8b"


def _looks_like_pdf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"%PDF"
    except OSError:
        return False


def _looks_like_gzip(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(2) == _GZIP_MAGIC
    except OSError:
        return False


def _unpack_source(downloaded: Path, dest_dir: Path) -> Path | None:
    """Unpack the e-print download into *dest_dir*; return path to a tex root.

    The "tex root" is either a directory containing extracted files (for a
    tarball) or a single .tex file (for a bare gzipped tex).

    Returns None if the payload is something we can't process (e.g. PDF).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)

    if not _looks_like_gzip(downloaded):
        # arxiv occasionally serves a raw PDF when there's no LaTeX source.
        # We can't convert that here — let the regular PDF engine catch it.
        return None

    # Try as a tarball first; if that fails, treat as bare gzip(.tex).
    try:
        with tarfile.open(downloaded, "r:gz") as tar:
            tar.extractall(dest_dir)  # noqa: S202 — local files we just fetched
        return dest_dir
    except (tarfile.ReadError, EOFError):
        pass

    try:
        with gzip.open(downloaded, "rb") as gz:
            data = gz.read()
        single_tex = dest_dir / "main.tex"
        single_tex.write_bytes(data)
        return single_tex
    except (OSError, EOFError):
        return None


def _find_main_tex(root: Path) -> Path | None:
    """Locate the .tex file that contains \\documentclass.

    Falls back to the largest .tex by file size if no clear main is found.
    Returns None if there are no .tex files at all.
    """
    if root.is_file() and root.suffix.lower() == ".tex":
        return root

    candidates = list(root.rglob("*.tex"))
    if not candidates:
        return None

    for c in candidates:
        try:
            head = c.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "\\documentclass" in head:
            return c

    # No \documentclass found — fall back to largest .tex.
    return max(candidates, key=lambda p: p.stat().st_size)


def _tex_to_text(tex_path: Path) -> str:
    """Convert a .tex file to plain text via pylatexenc.

    pylatexenc handles most common LaTeX macros and produces clean output
    for prose-heavy papers. Math-heavy papers will see equation source
    leak through — accepted trade-off for the much cleaner overall text
    versus PDF extraction.
    """
    from pylatexenc.latex2text import LatexNodes2Text

    tex = tex_path.read_text(encoding="utf-8", errors="replace")
    converter = LatexNodes2Text(math_mode="text", strict_latex_spaces=False)
    return converter.latex_to_text(tex)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(
    query:      str,
    num_papers: int,
    store,      # paper_store.PaperStore
    prompt_idx: int,
) -> dict[str, int]:
    """Browser-driven arxiv TeX-source download + plain-text conversion.

    Same signature as the other engines so it slots into Argos' dispatch
    without special casing. Records sightings with `kind="text"` so the
    store's per-format tracking stays accurate.

    Returns:
        {"downloaded": N, "already_in_store": N, "failed": N}.
    """
    from ..paper_store import derive_paper_id

    tally: dict[str, int] = {"downloaded": 0, "already_in_store": 0, "failed": 0}
    download_dir = Path(tempfile.mkdtemp(prefix="arxiv_texsrc_"))

    page_size = _round_page_size(num_papers)
    url = ARXIV_SEARCH_URL.format(
        query=urllib.parse.quote_plus(query),
        size=page_size,
    )

    print(f"\n[arxiv_texsource] launching Chrome (download dir: {download_dir})")
    print(f'[arxiv_texsource] searching for "{query}" via {url}')

    driver = None
    try:
        driver = _build_driver(download_dir)
        driver.get(url)

        try:
            WebDriverWait(driver, SEARCH_READY_TIMEOUT_SECONDS).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "li.arxiv-result"))
            )
        except TimeoutException:
            print("[arxiv_texsource] no results rendered (timeout). Aborting.")
            return tally

        results = _parse_results(driver, num_papers)
        if not results:
            print("[arxiv_texsource] zero results parsed from page.")
            return tally

        print(f"[arxiv_texsource] parsed {len(results)} result(s) from page.")
        total = len(results)

        for idx, hit in enumerate(results, start=1):
            arxiv_id = hit["arxiv_id"]
            title    = hit["title"] or f"arxiv:{arxiv_id}"
            bib = {
                "title":          title,
                "authors":        [],
                "year":           None,
                "doi":            None,
                "arxiv_id":       arxiv_id,
                "citation_count": None,
            }
            paper_id = derive_paper_id(arxiv_id=arxiv_id, doi=None, title=title)
            found_by = {"engine": ENGINE_NAME, "prompt_idx": prompt_idx, "query": query}

            print(f"[arxiv_texsource {idx}/{total}] {title} ({arxiv_id})")

            # Format-specific dedup: text-version may not be present yet even
            # if a PDF copy exists from a sibling engine — we want to download
            # the tex source in that case.
            if store.has(paper_id, kind="text"):
                print(f"  -> text already in store as {paper_id}.txt, recording sighting\n")
                store.note(paper_id, bib, found_by, "already_in_store", kind="text")
                tally["already_in_store"] += 1
                continue

            seen_before = {e.name for e in download_dir.iterdir()}
            eprint_url  = ARXIV_EPRINT_URL.format(arxiv_id=arxiv_id)
            try:
                driver.get(eprint_url)
            except WebDriverException as exc:
                print(f"  -> navigation failed: {exc}\n")
                store.note(paper_id, bib, found_by, "failed", kind="text")
                tally["failed"] += 1
                continue

            new_file = _wait_for_new_file(download_dir, seen_before)
            if new_file is None:
                print("  -> timed out waiting for source download\n")
                store.note(paper_id, bib, found_by, "failed", kind="text")
                tally["failed"] += 1
                continue

            # arxiv sometimes serves a PDF when there's no .tex source — bail
            # cleanly and let the PDF engine handle that paper.
            if _looks_like_pdf(new_file):
                print("  -> e-print payload was a PDF (no TeX source); skipping\n")
                store.note(paper_id, bib, found_by, "failed", kind="text")
                tally["failed"] += 1
                continue

            extract_dir = Path(tempfile.mkdtemp(prefix=f"texsrc_{paper_id}_"))
            try:
                tex_root = _unpack_source(new_file, extract_dir)
                if tex_root is None:
                    print("  -> could not unpack e-print payload\n")
                    store.note(paper_id, bib, found_by, "failed", kind="text")
                    tally["failed"] += 1
                    continue

                main_tex = _find_main_tex(tex_root)
                if main_tex is None:
                    print("  -> no .tex file in extracted source\n")
                    store.note(paper_id, bib, found_by, "failed", kind="text")
                    tally["failed"] += 1
                    continue

                try:
                    plain = _tex_to_text(main_tex)
                except Exception as exc:  # noqa: BLE001
                    print(f"  -> pylatexenc conversion failed: {exc}\n")
                    store.note(paper_id, bib, found_by, "failed", kind="text")
                    tally["failed"] += 1
                    continue

                if not plain.strip():
                    print("  -> conversion produced empty text\n")
                    store.note(paper_id, bib, found_by, "failed", kind="text")
                    tally["failed"] += 1
                    continue

                dest = store.path_for(paper_id, kind="text")
                dest.write_text(plain, encoding="utf-8")
                print(f"  -> converted to {paper_id}.txt ({len(plain)} chars)\n")
                store.note(paper_id, bib, found_by, "downloaded", kind="text")
                tally["downloaded"] += 1

            finally:
                shutil.rmtree(extract_dir, ignore_errors=True)
                try:
                    new_file.unlink()
                except OSError:
                    pass

            if idx < total:
                time.sleep(INTER_DOWNLOAD_DELAY_SECONDS)

    finally:
        if driver is not None:
            try:
                driver.quit()
            except WebDriverException:
                pass
        shutil.rmtree(download_dir, ignore_errors=True)

    return tally
