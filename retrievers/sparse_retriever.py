"""Sparse retriever for RAG pipeline."""

import pickle
import bm25s
import json


class SparseRetriever:
    def __init__(self, bm25_path: str, chunk_lookup_path: str | None = None,
                 chunk_lookup: dict | None = None):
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
        qtokens = bm25s.tokenize([query])
        results, scores = self.bm25.retrieve(qtokens, k=k)
        indices = results[0]
        return [self.chunk_lookup[str(i)] for i in indices]

    def retrieve_with_scores(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        qtokens = bm25s.tokenize([query])
        results, scores = self.bm25.retrieve(qtokens, k=k)
        indices = results[0]
        score_vals = scores[0]
        return [(self.chunk_lookup[str(i)], float(s))
                for i, s in zip(indices, score_vals)]