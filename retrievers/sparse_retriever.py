"""Sparse retriever for RAG pipeline. Loads BM25 index and chunk lookup from disk."""

import pickle
import bm25s
import json

class SparseRetriever:
    def __init__(self, bm25_path: str, chunk_lookup_path: str | None = None,
                 chunk_lookup: dict | None = None):
        """Initialize the sparse retriever.
        Args:
            bm25_path: path to the BM25 index
            chunk_lookup_path: path to the chunk lookup JSON (ignored if chunk_lookup given)
            chunk_lookup: pre-loaded chunk lookup dict to avoid duplicate loading
        """
        with open(bm25_path, "rb") as f:
            self.bm25 = pickle.load(f)
        if chunk_lookup is not None:
            self.chunk_lookup = chunk_lookup
        elif chunk_lookup_path is not None:
            with open(chunk_lookup_path, encoding="utf-8") as f:
                self.chunk_lookup = json.load(f)
        else:
            raise ValueError("Must provide either chunk_lookup_path or chunk_lookup")
    
    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """Retrieve the top k chunks from the BM25 index.
        Args:
            query: the query to retrieve
            k: the number of chunks to retrieve
        Returns:
            a list of chunks
        """
        qtokens = bm25s.tokenize([query])
        results, scores = self.bm25.retrieve(qtokens, k=k)
        indices = results[0]
        return [self.chunk_lookup[str(i)] for i in indices]

    def retrieve_with_scores(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        """Retrieve top k chunks with their BM25 scores."""
        qtokens = bm25s.tokenize([query])
        results, scores = self.bm25.retrieve(qtokens, k=k)
        indices = results[0]
        score_vals = scores[0]
        return [(self.chunk_lookup[str(i)], float(s))
                for i, s in zip(indices, score_vals)]