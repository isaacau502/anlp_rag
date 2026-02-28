"""Wikipedia scraper using the MediaWiki Action API.

Fetches Wikipedia pages via the API (no HTML parsing), extracts
section-structured plain text, and saves one JSON file per article
into data/raw/<output_subdir>/.

Usage:
    python scraping/scrape_wikipedia_api.py --config config/sites.yaml [--force]
"""

import argparse
import json
import os
import re
import time
from datetime import date
from urllib.parse import unquote, urlparse

import requests
import yaml

API_ENDPOINT = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "CMU-RAGPipeline/1.0 (educational project)"

SKIP_HEADINGS = {
    "references", "external links", "see also", "further reading",
    "notes", "bibliography", "citations",
}

SECTION_RE = re.compile(r"^(={2,})\s*(.+?)\s*\1\s*$", re.MULTILINE)


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def title_from_url(url: str) -> str:
    path = urlparse(url).path
    return path.rsplit("/", 1)[-1]


def fetch_extract(title: str) -> dict | None:
    """Call the MediaWiki Action API and return the page dict, or None on failure."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": True,
        "redirects": 1,
        "titles": title,
    }
    resp = requests.get(
        API_ENDPOINT,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=15,
    )
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})

    if "-1" in pages:
        return None

    page_id = next(iter(pages))
    return pages[page_id]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text)


def parse_sections(raw_text: str) -> list[dict]:
    """Split API plain text on == Header == markers into structured sections."""
    raw_text = normalize_whitespace(raw_text)

    parts: list[tuple[str, str]] = []
    last_end = 0
    last_heading = "Introduction"

    for m in SECTION_RE.finditer(raw_text):
        body = raw_text[last_end:m.start()].strip()
        if body:
            parts.append((last_heading, body))
        last_heading = m.group(2).strip()
        last_end = m.end()

    trailing = raw_text[last_end:].strip()
    if trailing:
        parts.append((last_heading, trailing))

    sections = []
    for heading, text in parts:
        if heading.lower() in SKIP_HEADINGS:
            continue
        sections.append({"heading": heading, "text": text})

    return sections


def scrape_wikipedia(config_path: str, force: bool):
    config = load_config(config_path)
    wiki_cfg = config.get("wikipedia")
    if not wiki_cfg or not isinstance(wiki_cfg, dict):
        print("Error: no 'wikipedia' section found in config.")
        return

    output_subdir = wiki_cfg.get("output_subdir", "wikipedia")
    output_dir = os.path.join("data", "raw", output_subdir)
    os.makedirs(output_dir, exist_ok=True)

    sites = wiki_cfg.get("sites", [])
    if not sites:
        print("Error: 'wikipedia.sites' list is empty or missing.")
        return

    for i, entry in enumerate(sites):
        url = entry if isinstance(entry, str) else entry.get("url", "")
        if not url:
            continue

        raw_title = title_from_url(url)
        display_title = unquote(raw_title)
        print(f"  [{i + 1}/{len(sites)}] Fetching: {display_title}...", end=" ", flush=True)

        resolved_name = raw_title.replace(" ", "_")
        out_path = os.path.join(output_dir, f"wikipedia_{resolved_name}.json")

        if os.path.exists(out_path) and not force:
            print("skipped (already exists)")
            if i < len(sites) - 1:
                time.sleep(1)
            continue

        try:
            page = fetch_extract(raw_title)
        except Exception as e:
            print(f"FAILED: {e}")
            if i < len(sites) - 1:
                time.sleep(1)
            continue

        if page is None:
            print("WARNING: page does not exist, skipping.")
            if i < len(sites) - 1:
                time.sleep(1)
            continue

        extract = page.get("extract", "")
        resolved_title = page.get("title", display_title)

        if not extract:
            print("WARNING: empty extract, skipping.")
            if i < len(sites) - 1:
                time.sleep(1)
            continue

        if "may refer to:" in extract:
            print("WARNING: likely a disambiguation page.")

        resolved_name = resolved_title.replace(" ", "_")
        out_path = os.path.join(output_dir, f"wikipedia_{resolved_name}.json")

        sections = parse_sections(extract)
        record = {
            "source_url": url,
            "title": resolved_title,
            "scraped_date": date.today().isoformat(),
            "sections": sections,
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)

        total_chars = sum(len(s["text"]) for s in sections)
        print(f"saved ({len(sections)} sections, {total_chars:,} chars)")

        if i < len(sites) - 1:
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(
        description="Scrape Wikipedia articles via the MediaWiki Action API"
    )
    parser.add_argument("--config", required=True, help="Path to sites.yaml config file")
    parser.add_argument("--force", action="store_true", help="Re-scrape even if output file exists")
    args = parser.parse_args()

    scrape_wikipedia(args.config, args.force)


if __name__ == "__main__":
    main()
