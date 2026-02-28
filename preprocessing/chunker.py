import argparse
import json
import os
import re
from pathlib import Path

import nltk
from nltk.tokenize import sent_tokenize


def parse_args():
    p = argparse.ArgumentParser(description="Chunk scraped documents for RAG indexing")
    p.add_argument("--input-dir", default="data/raw",
                    help="Root directory containing scraped JSON files")
    p.add_argument("--output", default="data/chunks/all_chunks.jsonl",
                    help="Output JSONL file path")
    p.add_argument("--chunk-size", type=int, default=256,
                    help="Max words per chunk")
    p.add_argument("--overlap", type=int, default=25,
                    help="Overlap in words between consecutive chunks")
    p.add_argument("--min-words", type=int, default=10,
                    help="Drop chunks with fewer than this many words")
    p.add_argument("--max-words", type=int, default=1000,
                    help="Drop chunks with more than this many words")
    return p.parse_args()


def clean_text(text: str) -> str:
    """Collapse runs of whitespace into single spaces and strip."""
    return re.sub(r"\s+", " ", text).strip()


def sentence_chunk(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split *text* into word-bounded chunks using sentence boundaries.

    Sentences longer than *chunk_size* words are emitted as their own chunk
    rather than being dropped.
    """
    sentences = sent_tokenize(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent.split())

        if current_len + sent_len > chunk_size and current:
            chunks.append(" ".join(current))

            keep: list[str] = []
            keep_len = 0
            for s in reversed(current):
                s_len = len(s.split())
                if keep_len + s_len > overlap:
                    break
                keep.insert(0, s)
                keep_len += s_len

            current = keep
            current_len = keep_len

        current.append(sent)
        current_len += sent_len

    if current:
        chunks.append(" ".join(current))

    return chunks


def process_section_doc(doc: dict, id_prefix: str,
                        chunk_size: int, overlap: int) -> list[dict]:
    """Chunk a Wikipedia-style document that has a ``sections`` list."""
    records: list[dict] = []
    for sec_idx, section in enumerate(doc["sections"]):
        heading = section.get("heading", "")
        text = section.get("text", "")
        if not text or not text.strip():
            continue

        full_text = f"{heading}: {text}" if heading else text
        full_text = clean_text(full_text)
        word_count = len(full_text.split())

        if word_count <= chunk_size:
            chunk_texts = [full_text]
        else:
            chunk_texts = sentence_chunk(full_text, chunk_size, overlap)

        for chunk_idx, ct in enumerate(chunk_texts):
            ct = clean_text(ct)
            if not ct:
                continue
            records.append({
                "id": f"{id_prefix}_sec{sec_idx}_chunk{chunk_idx}",
                "text": ct,
                "source_url": doc.get("source_url", ""),
                "title": doc.get("title", ""),
                "section_heading": heading or None,
            })

    return records


def process_general_doc(doc: dict, id_prefix: str,
                        chunk_size: int, overlap: int) -> list[dict]:
    """Chunk a general-scrape document that has a ``content`` field."""
    text = doc.get("content", "")
    if not text or not text.strip():
        return []

    tables = doc.get("tables") or []
    if tables:
        text = text + "\n\n" + "\n\n".join(tables)

    text = clean_text(text)
    chunk_texts = sentence_chunk(text, chunk_size, overlap)

    records: list[dict] = []
    for chunk_idx, ct in enumerate(chunk_texts):
        ct = clean_text(ct)
        if not ct:
            continue
        records.append({
            "id": f"{id_prefix}_chunk{chunk_idx}",
            "text": ct,
            "source_url": doc.get("source_url", ""),
            "title": doc.get("title", ""),
            "section_heading": None,
        })

    return records


def main():
    args = parse_args()

    nltk.download("punkt_tab", quiet=True)

    input_dir = Path(args.input_dir)
    json_files = sorted(input_dir.rglob("*.json"))

    if not json_files:
        return

    all_chunks: list[dict] = []
    seen_ids: set[str] = set()
    stats = {"section": 0, "sentence": 0, "skipped": 0}

    for filepath in json_files:
        rel = filepath.relative_to(input_dir)
        subdir = rel.parts[0] if len(rel.parts) > 1 else "_root"
        stem = filepath.stem
        id_prefix = f"{subdir}_{stem}"

        try:
            with open(filepath, encoding="utf-8") as f:
                doc = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Skipping {filepath}: {exc}")
            stats["skipped"] += 1
            continue

        if "sections" in doc:
            records = process_section_doc(doc, id_prefix, args.chunk_size, args.overlap)
            stat_key = "section"
        elif "content" in doc:
            records = process_general_doc(doc, id_prefix, args.chunk_size, args.overlap)
            stat_key = "sentence"
        else:
            print(f"Skipping {filepath}: no sections or content")
            stats["skipped"] += 1
            continue

        if records:
            stats[stat_key] += 1
        else:
            print(f"Zero chunks produced from {filepath}")
            stats["skipped"] += 1

        for rec in records:
            if rec["id"] in seen_ids:
                print(f"Duplicate chunk ID: {rec['id']}")
            seen_ids.add(rec["id"])

        all_chunks.extend(records)


    before_filter = len(all_chunks)
    all_chunks = [
        c for c in all_chunks
        if args.min_words <= len(c["text"].split()) <= args.max_words
    ]
    filtered_out = before_filter - len(all_chunks)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out:
        for rec in all_chunks:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total = len(all_chunks)
    if total:
        word_counts = [len(c["text"].split()) for c in all_chunks]
        avg_wc = sum(word_counts) / total
        min_wc = min(word_counts)
        max_wc = max(word_counts)
    else:
        avg_wc = min_wc = max_wc = 0

    total_files = stats["section"] + stats["sentence"] + stats["skipped"]
    print(
        f"Processed: {total_files} files "
        f"({stats['sentence']} sentence-chunked, "
        f"{stats['section']} section-chunked, "
        f"{stats['skipped']} skipped)"
    )
    print(f"Total chunks: {total:,} ({filtered_out} filtered out by min/max word limits)")
    print(f"Avg chunk size: {avg_wc:.0f} words")
    print(f"Min: {min_wc} words | Max: {max_wc} words")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
