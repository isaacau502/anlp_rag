"""Wikipedia scraper for a RAG pipeline.

Fetches Wikipedia pages, extracts section-structured text, and saves
one JSON file per article into data/raw/.

Usage:
    python scraping/scrape_wikipedia.py --url-file scraping/wikipedia_urls.txt [--force]
"""

import argparse
import json
import os
import re
import time
from datetime import date
from urllib.parse import unquote, urlparse

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

HEADERS = {"User-Agent": "WikiScraper/1.0 (educational RAG project; BeautifulSoup)"}
SKIP_HEADINGS = {
    "references", "external links", "see also", "further reading",
    "notes", "bibliography", "citations",
}
OUTPUT_DIR = os.path.join("data", "raw", "wikipedia")


def fetch_page(url: str) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "lxml")


def clean_text(text: str) -> str:
    text = re.sub(r"\[[\d\w\s,]+\]", "", text)      # [1], [a], [citation needed]
    text = re.sub(r"\[edit\]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _flatten_table(table: Tag) -> str:
    headers: list[str] = []
    for th in table.find_all("th"):
        h = th.get_text(" ", strip=True)
        if h:
            headers.append(h)

    rows_text: list[str] = []
    for tr in table.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if not cells:
            continue
        values = [c.get_text(" ", strip=True) for c in cells]
        if headers and len(values) == len(headers):
            row = ", ".join(f"{h}: {v}" for h, v in zip(headers, values))
        else:
            row = ", ".join(v for v in values if v)
        if row:
            rows_text.append(row)
    return ". ".join(rows_text)


def _collect_text(elements: list) -> str:
    """Collect text from a list of sibling elements (p, ul/ol, blockquote, dl, table)."""
    parts: list[str] = []
    for el in elements:
        if not isinstance(el, Tag):
            continue
        if el.name == "p":
            t = el.get_text(" ", strip=True)
            if t:
                parts.append(t)
        elif el.name in ("ul", "ol"):
            items = [li.get_text(" ", strip=True) for li in el.find_all("li", recursive=False)]
            joined = ". ".join(item for item in items if item)
            if joined:
                parts.append(joined)
        elif el.name == "blockquote":
            t = el.get_text(" ", strip=True)
            if t:
                parts.append(t)
        elif el.name == "dl":
            items = [dd.get_text(" ", strip=True) for dd in el.find_all("dd")]
            joined = ". ".join(item for item in items if item)
            if joined:
                parts.append(joined)
        elif el.name == "div" and "quotebox" in el.get("class", []):
            t = el.get_text(" ", strip=True)
            if t:
                parts.append(t)
        elif el.name == "table" and "infobox" not in el.get("class", []):
            if "wikitable" in el.get("class", []) or "sortable" in el.get("class", []):
                t = _flatten_table(el)
                if t:
                    parts.append(t)
    return " ".join(parts)


def _is_heading(tag: Tag) -> str | None:
    """Return the heading text if *tag* is a section heading, else None.

    Handles both layouts:
      - Legacy: bare <h2>/<h3>/<h4> with <span class="mw-headline">
      - Modern: <div class="mw-heading mw-heading2"> wrapping an <h2>
    """
    if tag.name in ("h2", "h3", "h4"):
        span = tag.find("span", class_="mw-headline")
        return (span or tag).get_text(strip=True)
    if tag.name == "div" and "mw-heading" in tag.get("class", []):
        h = tag.find(["h2", "h3", "h4"])
        if h:
            text = h.get_text(strip=True)
            return re.sub(r"\s*\[edit\]\s*$", "", text)
    return None


def extract_sections(soup: BeautifulSoup) -> list[dict]:
    wrapper = soup.find("div", id="mw-content-text")
    content = wrapper.find("div", class_="mw-parser-output") if wrapper else None
    if not content:
        return []

    sections: list[dict] = []
    current_heading = "Introduction"
    current_elements: list = []

    for child in content.children:
        if not isinstance(child, Tag):
            continue

        heading_text = _is_heading(child)
        if heading_text is not None:
            text = clean_text(_collect_text(current_elements))
            if text and current_heading.lower() not in SKIP_HEADINGS:
                sections.append({"heading": current_heading, "text": text})

            current_heading = heading_text
            current_elements = []
        else:
            current_elements.append(child)

    text = clean_text(_collect_text(current_elements))
    if text and current_heading.lower() not in SKIP_HEADINGS:
        sections.append({"heading": current_heading, "text": text})

    return sections


def slug_from_url(url: str) -> str:
    path = urlparse(url).path
    return path.rsplit("/", 1)[-1]


def scrape_article(url: str) -> dict:
    soup = fetch_page(url)
    h1 = soup.find("h1", id="firstHeading")
    title = h1.get_text(strip=True) if h1 else slug_from_url(url)
    return {
        "source_url": url,
        "title": title,
        "scraped_date": date.today().isoformat(),
        "sections": extract_sections(soup),
    }


def load_urls(path: str) -> list[str]:
    urls: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return urls


def main():
    parser = argparse.ArgumentParser(description="Scrape Wikipedia articles for a RAG pipeline")
    parser.add_argument("--url-file", required=True, help="Text file with one Wikipedia URL per line")
    parser.add_argument("--force", action="store_true", help="Re-scrape even if output file exists")
    args = parser.parse_args()

    urls = load_urls(args.url_file)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for i, url in enumerate(urls):
        slug = slug_from_url(url)
        out_path = os.path.join(OUTPUT_DIR, f"wikipedia_{slug}.json")

        if os.path.exists(out_path) and not args.force:
            print(f"  Skipping: {unquote(slug)} (already exists)")
            continue

        try:
            print(f"  Scraping: {unquote(slug)}...", end=" ", flush=True)
            data = scrape_article(url)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            total_chars = sum(len(s["text"]) for s in data["sections"])
            print(f"saved ({len(data['sections'])} sections, {total_chars:,} chars)")
        except Exception as e:
            print(f"FAILED: {e}")

        if i < len(urls) - 1:
            time.sleep(1)


if __name__ == "__main__":
    main()
