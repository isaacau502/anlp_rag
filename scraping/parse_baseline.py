"""Parse locally saved Wikipedia .htm files from data/baseline_data/.

Reuses the section extraction logic from scrape_wikipedia.py but reads
from disk instead of fetching over the network.

Usage:
    python scraping/parse_baseline.py [--force]
"""

import argparse
import glob
import json
import os
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote

from bs4 import BeautifulSoup, Tag

BASELINE_DIR = os.path.join("data", "baseline_data")
OUTPUT_DIR = os.path.join("data", "raw", "wikipedia")

SKIP_HEADINGS = {
    "references", "external links", "see also", "further reading",
    "notes", "bibliography", "citations",
}


def clean_text(text: str) -> str:
    text = re.sub(r"\[[\d\w\s,]+\]", "", text)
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


def slug_from_filename(filename: str) -> str:
    """'Andrew Carnegie - Wikipedia.htm' -> 'Andrew_Carnegie'"""
    name = filename.removesuffix(".htm")
    name = name.removesuffix(" - Wikipedia")
    return name.replace(" ", "_")


def source_url_from_slug(slug: str) -> str:
    return f"https://en.wikipedia.org/wiki/{quote(slug)}"


def parse_file(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "lxml")

    h1 = soup.find("h1", id="firstHeading") or soup.find("span", class_="mw-page-title-main")
    filename = os.path.basename(filepath)
    slug = slug_from_filename(filename)

    title = h1.get_text(strip=True) if h1 else slug.replace("_", " ")
    return {
        "source_url": source_url_from_slug(slug),
        "title": title,
        "scraped_date": date.today().isoformat(),
        "sections": extract_sections(soup),
    }


def main():
    parser = argparse.ArgumentParser(description="Parse baseline Wikipedia .htm files into RAG-ready JSON")
    parser.add_argument("--force", action="store_true", help="Re-parse even if output file exists")
    args = parser.parse_args()

    htm_files = sorted(glob.glob(os.path.join(BASELINE_DIR, "*.htm")))
    if not htm_files:
        print(f"No .htm files found in {BASELINE_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Found {len(htm_files)} .htm files in {BASELINE_DIR}\n")

    for filepath in htm_files:
        filename = os.path.basename(filepath)
        slug = slug_from_filename(filename)
        out_path = os.path.join(OUTPUT_DIR, f"wikipedia_{slug}.json")

        if os.path.exists(out_path) and not args.force:
            print(f"  Skipping: {slug} (already exists)")
            continue

        try:
            print(f"  Parsing: {filename}...", end=" ", flush=True)
            data = parse_file(filepath)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            total_chars = sum(len(s["text"]) for s in data["sections"])
            print(f"saved ({len(data['sections'])} sections, {total_chars:,} chars)")
        except Exception as e:
            print(f"FAILED: {e}")

    total = len(glob.glob(os.path.join(OUTPUT_DIR, "wikipedia_*.json")))
    print(f"\nDone. {total} JSON files in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
