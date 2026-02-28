"""Build FAISS and BM25 indices from chunked documents.

Reads chunks from a JSONL file, embeds them, and builds both
dense (FAISS) and sparse (BM25) indices for hybrid retrieval.

Usage:
    python indexing/build_indices.py --chunks data/chunks/all_chunks.jsonl

Output:
    data/indices/embeddings.npy    - numpy array of chunk embeddings
    data/indices/faiss.index       - FAISS index for dense retrieval
    data/indices/bm25.pkl          - pickled BM25 index for sparse retrieval
    data/indices/chunk_lookup.json - maps index position -> chunk metadata
"""

import argparse
import json
import os
import pickle
import numpy as np
import sentence_transformers
import faiss
import bm25s



OUTPUT_DIR = os.path.join("data", "indices")
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_chunks(chunks_path: str) -> list[dict]:
    """Load all chunks from JSONL file."""
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    print(f"Loaded {len(chunks)} chunks")
    return chunks


def build_chunk_lookup(chunks: list[dict]) -> dict:
    """Create a mapping from index position (int) to chunk metadata."""
    chunk_lookup = dict()
    for i, chunk in enumerate(chunks):
        chunk_lookup[str(i)] = chunk
    return chunk_lookup


def embed_chunks(chunks: list[dict], model_name: str) -> np.ndarray:
    """Embed all chunk texts using a sentence-transformers model.
    Args:
        chunks: list of chunk dicts (each has a 'text' field)
        model_name: name of the sentence-transformers model
    
    Returns:
        numpy array of shape (num_chunks, embedding_dim)
    """
    model = sentence_transformers.SentenceTransformer(model_name)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings


def build_faiss_index(embeddings: np.ndarray):
    """Build a FAISS index from embeddings.
    
    Use IndexFlatIP (inner product) with L2-normalized vectors,
    which is equivalent to cosine similarity.
    
    Args:
        embeddings: numpy array of shape (num_chunks, embedding_dim)
    
    Returns:
        a FAISS index with all embeddings added
    """
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index
    


def build_bm25_index(chunks: list[dict]):
    """Build a BM25 index from chunk texts.
    
    Args:
        chunks: list of chunk dicts (each has a 'text' field)
    
    Returns:
        a fitted bm25s.BM25 retriever
    """
    texts = [chunk["text"] for chunk in chunks]
    tokens = bm25s.tokenize(texts)
    retriever = bm25s.BM25()
    retriever.index(tokens)
    return retriever



def save_all(embeddings, faiss_index, bm25_index, chunk_lookup):
    """Save all indices and lookup to disk."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(os.path.join(OUTPUT_DIR, "embeddings.npy"), embeddings)
    faiss.write_index(faiss_index, os.path.join(OUTPUT_DIR, "faiss.index"))
    with open(os.path.join(OUTPUT_DIR, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25_index, f)
    with open(os.path.join(OUTPUT_DIR, "chunk_lookup.json"), "w", encoding="utf-8") as f:
        json.dump(chunk_lookup, f, indent=2, ensure_ascii=False)
    print(f"Saved indices to {OUTPUT_DIR}")
    


def main():
    parser = argparse.ArgumentParser(description="Build retrieval indices")
    parser.add_argument("--chunks", default="data/chunks/all_chunks.jsonl",
                        help="Path to chunks JSONL file")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
                        help="Sentence-transformers model name")
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    chunk_lookup = build_chunk_lookup(chunks)

    # Step 3: Embed chunks
    print(f"Embedding with {args.embedding_model}...")
    embeddings = embed_chunks(chunks, args.embedding_model)

    print("Building FAISS index...")
    faiss_index = build_faiss_index(embeddings)
    print("Building BM25 index...")
    bm25_index = build_bm25_index(chunks)

    print("Saving indices...")
    save_all(embeddings, faiss_index, bm25_index, chunk_lookup)

    print("Done!")


if __name__ == "__main__":
    main()