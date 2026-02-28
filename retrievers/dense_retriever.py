import json
from sentence_transformers import SentenceTransformer
import faiss

class DenseRetriever:
    def __init__(self, faiss_index_path: str, chunk_lookup_path: str | None = None,
                 chunk_lookup: dict | None = None):
        """Initialize the dense retriever.
        Args:
            faiss_index_path: path to the FAISS index
            chunk_lookup_path: path to the chunk lookup JSON (ignored if chunk_lookup given)
            chunk_lookup: pre-loaded chunk lookup dict to avoid duplicate loading
        """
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
        """Retrieve the top k chunks from the FAISS index.
        Args:
            query: the query to retrieve
            k: the number of chunks to retrieve
        Returns:
            a list of chunks
        """
        qemb = self.model.encode([query]).astype("float32")
        faiss.normalize_L2(qemb)
        distances, indices = self.faiss_index.search(qemb, k=k)
        return [self.chunk_lookup[str(i)] for i in indices[0]]

    def retrieve_with_scores(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        """Retrieve top k chunks with their cosine similarity scores."""
        qemb = self.model.encode([query]).astype("float32")
        faiss.normalize_L2(qemb)
        distances, indices = self.faiss_index.search(qemb, k=k)
        return [(self.chunk_lookup[str(i)], float(d))
                for i, d in zip(indices[0], distances[0])]