"""Rebuild the knowledge base: scrape (optional), chunk, and index.

Usage:
    python rebuild_kb.py                              # chunk + index only (default 256 words)
    python rebuild_kb.py --chunk-size 256 --overlap 25  # custom chunk params
    python rebuild_kb.py --scrape                     # scrape all categories first
    python rebuild_kb.py --scrape --category food     # scrape one category first
    python rebuild_kb.py --scrape --force             # re-scrape even already-scraped pages
"""

import argparse
import subprocess
import sys


def run(cmd):
    print(f"\n{'=' * 60}")
    print(f"Running: {' '.join(cmd)}")
    print("=" * 60)
    result = subprocess.run(cmd, stdin=sys.stdin)
    if result.returncode != 0:
        print(f"\nFailed at: {' '.join(cmd)}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Rebuild the RAG knowledge base")
    parser.add_argument("--scrape", action="store_true",
                        help="Run the scraper before chunking and indexing")
    parser.add_argument("--category", default=None,
                        help="Only scrape this category (requires --scrape)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-scrape of already-scraped pages")
    parser.add_argument("--chunk-size", type=int, default=None,
                        help="Max words per chunk (default: 256)")
    parser.add_argument("--overlap", type=int, default=None,
                        help="Overlap in words between chunks (default: 25)")
    args = parser.parse_args()

    if args.scrape:
        scrape_cmd = ["python", "scraping/scrape_general.py", "--config", "config/sites.yaml"]
        if args.category:
            scrape_cmd += ["--category", args.category]
        if args.force:
            scrape_cmd += ["--force"]
        run(scrape_cmd)

    chunk_cmd = ["python", "preprocessing/chunker.py"]
    if args.chunk_size is not None:
        chunk_cmd += ["--chunk-size", str(args.chunk_size)]
    if args.overlap is not None:
        chunk_cmd += ["--overlap", str(args.overlap)]
    run(chunk_cmd)
    run(["python", "indexing/build_indices.py"])

    print(f"\n{'=' * 60}")
    print("Knowledge base rebuilt successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
