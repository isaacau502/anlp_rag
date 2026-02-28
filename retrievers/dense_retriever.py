import json
from sentence_transformers import SentenceTransformer
import faiss

class DenseRetriever:
    def __init__(self, faiss_index_path: str, chunk_lookup_path: str | None = None,
                 chunk_lookup: dict | None = None):
        self.faiss_index = faiss.read_index(faiss_index_path)
        if chunk_lookup is not None:
            self.chunk_lookup = chunk_lookup
        elif chunk_lookup_path is not None:
            with open(chunk_lookup_path, encoding="utf-8") as f:
                self.chunk_lookup = json.load(f)
        else:
            raise ValueError("Must provide either chunk_lookup_path or chunk_lookup")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.model.eval()
        self.model.to("cpu")
    
    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        qemb = self.model.encode([query]).astype("float32")
        faiss.normalize_L2(qemb)
        distances, indices = self.faiss_index.search(qemb, k=k)
        return [self.chunk_lookup[str(i)] for i in indices[0]]

    def retrieve_with_scores(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        qemb = self.model.encode([query]).astype("float32")
        faiss.normalize_L2(qemb)
        distances, indices = self.faiss_index.search(qemb, k=k)
        return [(self.chunk_lookup[str(i)], float(d))
                for i, d in zip(indices[0], distances[0])]