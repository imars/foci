# src/memory/vector_memory.py
"""
VectorMemory — Real ChromaDB (persistent) with high-quality mxbai-embed-large via Ollama
Chroma-style API (.add, .query) for semantic heuristic routing and long-term memory.
Persistent under data/vector_memory/. Zero fallback — uses the exact model you pulled.
Fully compliant with project.yaml (all writes inside data/, sandbox-safe).
"""
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

class VectorMemory:
    def __init__(self, collection_name: str = "heuristic_routing", embedding_model: str = "mxbai-embed-large"):
        self.data_dir = Path("data/vector_memory")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model = embedding_model

        # Real ChromaDB persistent client
        self.client = chromadb.PersistentClient(path=str(self.data_dir))
        
        # Official Ollama embedding function (high-quality mxbai-embed-large)
        self.embedding_function = OllamaEmbeddingFunction(
            model_name=embedding_model,
            url="http://localhost:11434/api/embeddings"
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}
        )
        
        print(f"✅ [VectorMemory] Real ChromaDB ready — collection '{collection_name}' with {self.collection.count()} entries | model: {embedding_model}")

    def add(self, documents: List[str], metadatas: Optional[List[Dict]] = None):
        """ChromaDB .add — stores documents + metadata for future semantic lookup."""
        if not documents:
            return
        if metadatas is None:
            metadatas = [{} for _ in documents]
        
        # Auto-generate unique IDs
        ids = [f"doc_{len(self.collection.get()['ids']) + i}" for i in range(len(documents))]
        
        for meta, doc in zip(metadatas, documents):
            meta["text"] = doc
            meta["timestamp"] = datetime.now().isoformat()
        
        try:
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            print(f"💾 [VectorMemory] Added {len(documents)} document(s) — total now {self.collection.count()}")
        except Exception as e:
            print(f"⚠️ [VectorMemory] Write failed (non-fatal): {type(e).__name__}: {e}")

    def query(self, query_text: str, n_results: int = 3, threshold: float = 0.75) -> List[Dict]:
        """ChromaDB .query — returns top semantically similar entries with score."""
        if self.collection.count() == 0:
            return []
        
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["metadatas", "distances"]
        )
        
        response = []
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            score = 1 - distance  # convert distance to similarity
            if score >= threshold:
                response.append({
                    "metadata": results["metadatas"][0][i],
                    "score": float(score),
                    "distance": float(distance)
                })
        return response

# Singleton
_vector_memory_instance: Optional["VectorMemory"] = None
def get_vector_memory() -> VectorMemory:
    global _vector_memory_instance
    if _vector_memory_instance is None:
        _vector_memory_instance = VectorMemory()
    return _vector_memory_instance