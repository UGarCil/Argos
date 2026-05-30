"""
arxiv_browser_downloader.py
---------------------------
Selenium-driven arxiv scraper. A peer of `arxiv_downloader` (API) and
`semantic_scholar_downloader`, used to dodge HTTP 429s that hit the
arxiv API and its PDF endpoint.

The browser owns the full flow — search AND PDF download — because the
rate-limited request is the PDF fetch from `arxiv.org/pdf/<id>`. Doing
the search via browser but the PDF via urllib would defeat the point.

Strategy:
  1. Open Chrome with download prefs that:
       - send PDFs to a per-run temp dir
       - suppress the built-in PDF viewer so navigation triggers a download
  2. Navigate to https://arxiv.org/search/?query=...&size=<page_size>
  3. Parse each `li.arxiv-result` to extract arxiv_id + title.
  4. For each result, after dedup against the shared PaperStore:
       - navigate to https://arxiv.org/pdf/<arxiv_id>
       - wait for the file to land in the temp dir
       - move it to store.path_for(paper_id)
       - record the sighting

Dependencies:
    pip install selenium

A locally installed Chrome browser is required. Selenium 4's built-in
Selenium Manager fetches a matching chromedriver automatically.
"""

from __future__ import annotations

import os
import re
import shutil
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

ENGINE_NAME = "arxiv_browser"

ARXIV_SEARCH_URL = (
    "https://arxiv.org/search/?query={query}"
    "&searchtype=all&abstracts=show&order=-announced_date_first&size={size}"
)
ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"

# arxiv's search page only allows specific size values.
ALLOWED_PAGE_SIZES = (25, 50, 100, 200)

# How long to wait for a single PDF download to complete (seconds).
DOWNLOAD_TIMEOUT_SECONDS = 90.0

# How long to wait for the search-results DOM to be ready (seconds).
SEARCH_READY_TIMEOUT_SECONDS = 30.0

# Pause between successive PDF downloads to be polite even via the browser.
INTER_DOWNLOAD_DELAY_SECONDS = 4.0

# Flip to True for unattended/CI runs; False shows the browser so you can
# eyeball what is happening on first runs.
HEADLESS = True


# ---------------------------------------------------------------------------
# Driver helpers
# ---------------------------------------------------------------------------

_ARXIV_VERSION_RE = re.compile(r"v\d+$")


def _strip_arxiv_version(arxiv_id: str) -> str:
    """Drop the trailing `vN` from an arxiv id (e.g. '2305.12345v2' -> '2305.12345')."""
    return _ARXIV_VERSION_RE.sub("", arxiv_id.strip())


def _build_driver(download_dir: Path) -> webdriver.Chrome:
    """Construct a Chrome driver configured to auto-download PDFs to *download_dir*.

    `plugins.always_open_pdf_externally=True` is the key flag — without it
    Chrome would render the PDF in its built-in viewer instead of saving it.
    """
    opts = webdriver.ChromeOptions()
    if HEADLESS:
        opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1400,1000")

    prefs = {
        "download.default_directory":      str(download_dir.resolve()),
        "download.prompt_for_download":    False,
        "download.directory_upgrade":      True,
        "plugins.always_open_pdf_externally": True,
        "safebrowsing.enabled":            True,
    }
    opts.add_experimental_option("prefs", prefs)

    return webdriver.Chrome(options=opts)


def _wait_for_new_pdf(
    download_dir: Path,
    seen_before:  set[str],
    timeout:      float = DOWNLOAD_TIMEOUT_SECONDS,
) -> Path | None:
    """Block until a new, fully written PDF appears in *download_dir*.

    Chrome writes to `<name>.crdownload` while a download is in progress,
    then renames it on completion — so we wait for a `.pdf` whose
    `.crdownload` sibling has vanished and whose size has stopped growing.
    """
    deadline = time.time() + timeout

    while time.time() < deadline:
        for entry in download_dir.iterdir():
            if entry.name in seen_before:
                continue
            if entry.suffix.lower() != ".pdf":
                continue
            crdownload = download_dir / (entry.name + ".crdownload")
            if crdownload.exists():
                continue

            # Confirm the size has settled before declaring victory.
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
# Search-result parsing
# ---------------------------------------------------------------------------

def _round_page_size(n: int) -> int:
    """Snap *n* up to the nearest allowed arxiv search page size."""
    for s in ALLOWED_PAGE_SIZES:
        if n <= s:
            return s
    return ALLOWED_PAGE_SIZES[-1]


def _parse_results(driver: webdriver.Chrome, num_papers: int) -> list[dict]:
    """Return up to *num_papers* parsed result dicts from the current page.

    Each dict has keys: arxiv_id (no version), title.
    """
    items = driver.find_elements(By.CSS_SELECTOR, "li.arxiv-result")
    parsed: list[dict] = []

    for item in items[:num_papers]:
        # The first <a> in p.list-title points to /abs/<id>. We could also
        # read the visible text ("arXiv:1234.56789") but the href is the
        # more reliable source of the canonical id.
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
# Entry point
# ---------------------------------------------------------------------------

def run(
    query:      str,
    num_papers: int,
    store,      # paper_store.PaperStore — loose type to dodge import cycles
    prompt_idx: int,
) -> dict[str, int]:
    """Browser-driven arxiv download. Same signature as the API engines.

    Args:
        query:      Free-form arxiv query string (URL-encoded internally).
        num_papers: Max papers to fetch from the result page.
        store:      Shared PaperStore that owns dedup + manifest writes.
        prompt_idx: Index of the planner query driving this call.

    Returns:
        Tally of outcomes for this run, e.g.
        {"downloaded": 3, "already_in_store": 1, "failed": 1}.
    """
    from ..paper_store import derive_paper_id

    tally: dict[str, int] = {"downloaded": 0, "already_in_store": 0, "failed": 0}
    download_dir = Path(tempfile.mkdtemp(prefix="arxiv_browser_"))

    page_size = _round_page_size(num_papers)
    url = ARXIV_SEARCH_URL.format(
        query=urllib.parse.quote_plus(query),
        size=page_size,
    )

    print(f'\n[arxiv_browser] launching Chrome (download dir: {download_dir})')
    print(f'[arxiv_browser] searching for "{query}" via {url}')

    driver = None
    try:
        driver = _build_driver(download_dir)
        driver.get(url)

        # Wait for the results container to render. The site shows
        # `ol.breathe-horizontal` around results; falling back to any
        # `li.arxiv-result` keeps us flexible against minor markup tweaks.
        try:
            WebDriverWait(driver, SEARCH_READY_TIMEOUT_SECONDS).until(
                EC.presence_of_element_located((By.CSS_SELECTOR, "li.arxiv-result"))
            )
        except TimeoutException:
            print("[arxiv_browser] no results rendered (timeout). Aborting.")
            return tally

        results = _parse_results(driver, num_papers)
        if not results:
            print("[arxiv_browser] zero results parsed from page.")
            return tally

        print(f"[arxiv_browser] parsed {len(results)} result(s) from page.")

        total = len(results)
        for idx, hit in enumerate(results, start=1):
            arxiv_id = hit["arxiv_id"]
            title    = hit["title"] or f"arxiv:{arxiv_id}"
            bib      = {
                "title":          title,
                "authors":        [],     # not parsed; can be filled later if needed
                "year":           None,
                "doi":            None,
                "arxiv_id":       arxiv_id,
                "citation_count": None,
            }
            paper_id = derive_paper_id(
                arxiv_id=arxiv_id, doi=None, title=title,
            )
            found_by = {"engine": ENGINE_NAME, "prompt_idx": prompt_idx, "query": query}

            print(f"[arxiv_browser {idx}/{total}] {title} ({arxiv_id})")

            if store.has(paper_id):
                print(f"  -> already in store as {paper_id}, recording sighting\n")
                store.note(paper_id, bib, found_by, "already_in_store")
                tally["already_in_store"] += 1
                continue

            # Snapshot what's already in the temp dir so we can spot the new file.
            seen_before = {e.name for e in download_dir.iterdir()}

            pdf_url = ARXIV_PDF_URL.format(arxiv_id=arxiv_id)
            try:
                driver.get(pdf_url)
            except WebDriverException as exc:
                print(f"  -> navigation failed: {exc}\n")
                store.note(paper_id, bib, found_by, "failed")
                tally["failed"] += 1
                continue

            new_file = _wait_for_new_pdf(download_dir, seen_before)
            if new_file is None:
                print(f"  -> timed out waiting for PDF download\n")
                store.note(paper_id, bib, found_by, "failed")
                tally["failed"] += 1
                continue

            dest = store.path_for(paper_id)
            try:
                shutil.move(str(new_file), str(dest))
            except OSError as exc:
                print(f"  -> could not move downloaded file into store: {exc}\n")
                store.note(paper_id, bib, found_by, "failed")
                tally["failed"] += 1
                continue

            print(f"  -> downloaded as {paper_id}.pdf\n")
            store.note(paper_id, bib, found_by, "downloaded")
            tally["downloaded"] += 1

            if idx < total:
                time.sleep(INTER_DOWNLOAD_DELAY_SECONDS)

    finally:
        if driver is not None:
            try:
                driver.quit()
            except WebDriverException:
                pass
        # Best-effort cleanup of the per-run download dir.
        try:
            shutil.rmtree(download_dir, ignore_errors=True)
        except OSError:
            pass

    return tally
