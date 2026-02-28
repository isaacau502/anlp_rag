"""Hybrid retriever for RAG pipeline. Combines dense and sparse using reciprocal rank fusion."""

from retrievers.dense_retriever import DenseRetriever
from retrievers.sparse_retriever import SparseRetriever


class HybridRetriever:
    def __init__(self, dense_retriever: DenseRetriever, sparse_retriever: SparseRetriever, rrf_k: int = 60):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k

    def _rrf_merge(self, dense_chunks: list, sparse_chunks: list, k: int) -> list[tuple[dict, float]]:
        """Merge dense and sparse results using RRF. Returns list of (chunk, score) tuples."""
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, dict] = {}
        for rank, chunk in enumerate(dense_chunks):
            cid = chunk["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1 / (self.rrf_k + rank + 1)
            chunk_map[cid] = chunk
        for rank, chunk in enumerate(sparse_chunks):
            cid = chunk["id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0) + 1 / (self.rrf_k + rank + 1)
            chunk_map[cid] = chunk
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]
        return [(chunk_map[cid], rrf_scores[cid]) for cid in sorted_ids]

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        dense = self.dense_retriever.retrieve(query, k * 2)
        sparse = self.sparse_retriever.retrieve(query, k * 2)
        return [c for c, _ in self._rrf_merge(dense, sparse, k)]

    def retrieve_with_scores(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        dense = self.dense_retriever.retrieve(query, k * 2)
        sparse = self.sparse_retriever.retrieve(query, k * 2)
        return self._rrf_merge(dense, sparse, k)