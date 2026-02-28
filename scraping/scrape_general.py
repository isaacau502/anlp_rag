"""General web scraper for a RAG pipeline.

Reads site definitions from a YAML config, crawls pages via BFS up to a
configurable depth, fetches fully-rendered HTML with Playwright (headless
Chromium), extracts main content with trafilatura, deduplicates by content
hash, and writes one JSON file per page.

Usage:
    python scraping/scrape_general.py --config config/sites.yaml
    python scraping/scrape_general.py --config config/sites.yaml --category food
    python scraping/scrape_general.py --config config/sites.yaml --category food --force
"""

import argparse
import hashlib
import json
import msvcrt
import os
import re
import threading
import time
from collections import deque
from datetime import date
from urllib.parse import urljoin, urlparse, urlunparse

import tldextract
import trafilatura
import yaml
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------

SKIP_PATTERNS = [
    # CMS / infra
    "/cdn-cgi/", "/wp-admin/", "/wp-json/", "/wp-content/",
    # Auth / account
    "/login", "/signin", "/signup", "/register", "/account", "/my-account",
    "/board-member-login",
    # E-commerce / transactions / app internals
    "/cart", "/checkout", "/donate", "/give/", "/payment",
    "/tickets", "/subscribe", "/order",
    "/session", "/terminate", "/promotion/", "/shopping_cart",
    # Boilerplate pages
    "/privacy", "/terms", "/cookie", "/legal", "/disclaimer",
    "/site-map", "/sitemap", "/accessibility",
    "/contact", "/careers", "/jobs", "/employment", "/internship",
    "/financial-document", "/annual-report",
    "/advertise", "/sponsorship",
    # Archives / old events
    "/past-", "/archive", "/history/",
    # Data-heavy / analytics pages
    "baseballsavant.", "/statcast",
    # Navigation / utility
    "/search", "/tag/", "/author/", "/feed/", "/rss",
    "/print/", "/share/", "/embed/",
    # File extensions
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp",
    ".zip", ".gz", ".tar", ".xml", ".css", ".js",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    # Protocols
    "mailto:", "tel:", "javascript:",
]


def normalize_url(url: str) -> str:
    """Basic normalization: lowercase scheme+host, strip fragment & trailing slash."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") if parsed.path != "/" else "/"
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


def root_domain(url: str) -> str:
    """Return the registered root domain (e.g. 'cmu.edu' from 'www.cs.cmu.edu')."""
    ext = tldextract.extract(url)
    return f"{ext.domain}.{ext.suffix}".lower()


def domain_label(url: str) -> str:
    """Return the full netloc minus 'www.' prefix for display / filenames."""
    return urlparse(url).netloc.lower().removeprefix("www.")


_OLD_YEAR_RE = re.compile(r"[/\-_]20(?:0\d|1\d|2[0-3])(?=[/\-_]|$)")


def should_follow(link_url: str, base_url: str) -> bool:
    if root_domain(link_url) != root_domain(base_url):
        return False
    lower = link_url.lower()
    for pat in SKIP_PATTERNS:
        if pat in lower:
            return False
    if _OLD_YEAR_RE.search(urlparse(lower).path):
        return False
    return True


def url_to_filename(url: str) -> str:
    """Derive a filesystem-safe filename from a URL.

    https://www.picklesburgh.com/about  -> picklesburgh.com_about.json
    https://www.cmu.edu/about/          -> cmu.edu_about.json
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.strip("/")
    if path:
        path = re.sub(r"\.html?$", "", path)
        path = path.replace("/", "_")
        name = f"{host}_{path}"
    else:
        name = host
    name = re.sub(r"[^\w.\-]", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return f"{name}.json"


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def extract_title(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    tag = soup.find("title")
    if tag and tag.string:
        title = tag.string.strip()
        title = re.sub(r"\s*[|–—-]\s*[^|–—-]+$", "", title)
        return title
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    return ""


MAX_TABLE_ROWS = 30


def extract_tables(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    tables: list[str] = []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 2 or len(rows) > MAX_TABLE_ROWS:
            continue
        if not table.find("td"):
            continue
        row_strs: list[str] = []
        for tr in rows:
            cells = tr.find_all(["th", "td"])
            vals = [c.get_text(" ", strip=True) for c in cells]
            if any(vals):
                row_strs.append(" | ".join(vals))
        if row_strs:
            tables.append("\n".join(row_strs))
    return tables


def extract_links(html: str, page_url: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith("#"):
            continue
        absolute = urljoin(page_url, href)
        absolute = normalize_url(absolute)
        if absolute.startswith(("http://", "https://")) and should_follow(absolute, page_url):
            links.append(absolute)
    return links


# ---------------------------------------------------------------------------
# Playwright browser manager
# ---------------------------------------------------------------------------

class PlaywrightFetcher:
    """Headless Chromium fetcher — primary HTML source for all pages.

    A single browser instance is reused across the entire run.  Each page
    gets its own BrowserContext so cookies/state don't leak between sites.
    """

    def __init__(self):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)

    def fetch(self, url: str, timeout_ms: int = 5_000) -> str | None:
        context = self._browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        )
        page = context.new_page()
        try:
            page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
            page.wait_for_timeout(500)
        except Exception:
            page.close()
            context.close()
            return None
        try:
            return page.content()
        except Exception:
            return None
        finally:
            page.close()
            context.close()

    def close(self):
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()
        self._browser = None
        self._pw = None


# ---------------------------------------------------------------------------
# Core fetch + extract
# ---------------------------------------------------------------------------

def fetch_and_extract(url: str, pw_fetcher: PlaywrightFetcher):
    """Fetch a fully JS-rendered page via Playwright, then extract content
    with trafilatura.  Returns (html, text) or (None, None) on failure.
    """
    html = pw_fetcher.fetch(url)
    if not html:
        return None, None
    text = trafilatura.extract(html, include_tables=True, favor_recall=True)
    return html, text


# ---------------------------------------------------------------------------
# Skip listener — press 's' to skip the current URL
# ---------------------------------------------------------------------------

_skip = threading.Event()
_skip_site = threading.Event()
_pause = threading.Event()


def _key_listener():
    """Background thread: s=skip URL, r=next site, p=pause/resume."""
    while True:
        try:
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch in (b"s", b"S"):
                    _skip.set()
                elif ch in (b"r", b"R"):
                    _skip_site.set()
                elif ch in (b"p", b"P"):
                    if _pause.is_set():
                        _pause.clear()
                    else:
                        _pause.set()
        except Exception:
            break
        time.sleep(0.1)


def start_skip_listener():
    t = threading.Thread(target=_key_listener, daemon=True)
    t.start()


# ---------------------------------------------------------------------------
# Crawl one site entry
# ---------------------------------------------------------------------------

def crawl_site(
    seed_url: str,
    max_depth: int,
    output_dir: str,
    category: str,
    force: bool,
    seen_hashes: set[str],
    pw_fetcher: PlaywrightFetcher,
    stats: dict,
):
    queue: deque[tuple[str, int]] = deque()
    queue.append((normalize_url(seed_url), 0))
    visited: set[str] = set()

    while queue:
        if _skip_site.is_set():
            _skip_site.clear()
            print(f"[{category}] Skipping rest of site (pressed 'r')")
            break

        if _pause.is_set():
            print(f"\n[{category}] PAUSED — press 'p' to resume")
            while _pause.is_set():
                time.sleep(0.2)
            print(f"[{category}] Resumed\n")

        url, depth = queue.popleft()
        if url in visited:
            continue
        visited.add(url)

        try:
            out_path = os.path.join(output_dir, url_to_filename(url))
            already_exists = os.path.exists(out_path)

            if already_exists and not force:
                stats["skipped_exists"] += 1
                continue

            if _skip.is_set():
                _skip.clear()
                print(f"[{category}] {url} (depth {depth})... SKIPPED (pressed 's')")
                stats["skipped_short"] += 1
                continue

            print(f"[{category}] Scraping {url} (depth {depth})  [s=skip, r=next site]...", end=" ", flush=True)

            try:
                html, text = fetch_and_extract(url, pw_fetcher)
            except KeyboardInterrupt:
                raise
            if _skip.is_set():
                _skip.clear()
                print("SKIPPED (pressed 's')")
                stats["skipped_short"] += 1
                continue
            if html is None and text is None:
                print("FAILED (fetch error)")
                stats["failed"] += 1
                continue

            # Discover links before any content check
            if depth < max_depth and html:
                for link in extract_links(html, url):
                    if link not in visited:
                        queue.append((link, depth + 1))

            # Content threshold
            if not text or len(text) < 50:
                print(f"skipped (< 50 chars)")
                stats["skipped_short"] += 1
                continue

            # Dedup
            content_hash = hashlib.md5(text.encode()).hexdigest()
            if content_hash in seen_hashes:
                print("skipped (duplicate content)")
                stats["skipped_dup"] += 1
                continue
            seen_hashes.add(content_hash)

            

            title = extract_title(html) if html else ""
            tables = extract_tables(html) if html else []

            record = {
                "source_url": url,
                "domain": domain_label(url),
                "title": title,
                "scraped_date": date.today().isoformat(),
                "content": text,
                "tables": tables,
            }

            os.makedirs(output_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2, ensure_ascii=False)

            print(f"saved ({len(text):,} chars)")
            stats["saved"] += 1

        except KeyboardInterrupt:
            print("\nCtrl+C — stopping scraper.")
            raise


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="General web scraper for a RAG pipeline")
    parser.add_argument("--config", required=True, help="Path to sites.yaml config file")
    parser.add_argument("--category", default=None, help="Scrape only this category")
    parser.add_argument("--force", action="store_true", help="Re-scrape even if output file exists")
    parser.add_argument("--clean", action="store_true",
                        help="Delete all existing files in output dirs before scraping")
    args = parser.parse_args()

    config = load_config(args.config)

    categories = {}
    for key, val in config.items():
        if not isinstance(val, dict) or "sites" not in val:
            continue
        if args.category and key != args.category:
            continue
        categories[key] = val

    if not categories:
        if args.category:
            print(f"Error: category '{args.category}' not found in config.")
        else:
            print("Error: no scrapeable categories found in config.")
        return

    if args.clean:
        import shutil
        cleaned_dirs: set[str] = set()
        for cat_cfg in categories.values():
            d = os.path.join("data", "raw", cat_cfg["output_subdir"])
            if d not in cleaned_dirs and os.path.isdir(d):
                count = len([f for f in os.listdir(d) if f.endswith(".json")])
                shutil.rmtree(d)
                print(f"Cleaned {d}/ ({count} files removed)")
                cleaned_dirs.add(d)

    start_skip_listener()
    seen_hashes: set[str] = set()
    pw_fetcher = PlaywrightFetcher()
    stats = {"saved": 0, "failed": 0, "skipped_short": 0, "skipped_dup": 0, "skipped_exists": 0}

    try:
        for cat_name, cat_cfg in categories.items():
            output_dir = os.path.join("data", "raw", cat_cfg["output_subdir"])
            print(f"\n=== Category: {cat_name} (-> {output_dir}) ===")
            for site in cat_cfg["sites"]:
                crawl_site(
                    seed_url=site["url"],
                    max_depth=site.get("max_depth", 0),
                    output_dir=output_dir,
                    category=cat_name,
                    force=args.force,
                    seen_hashes=seen_hashes,
                    pw_fetcher=pw_fetcher,
                    stats=stats,
                )
    finally:
        pw_fetcher.close()

    print(f"\nSummary: {stats['saved']} saved, {stats['failed']} failed, "
          f"{stats['skipped_short']} skipped (short), {stats['skipped_dup']} duplicates, "
          f"{stats['skipped_exists']} skipped (already existed)")


if __name__ == "__main__":
    main()
