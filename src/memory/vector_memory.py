# src/memory/vector_memory.py
"""
VectorMemory — Chroma-style high-quality semantic memory for Foci
Uses Ollama embeddings (nomic-embed-text or mxbai-embed-large) for top-tier quality.
Persistent numpy + JSON backend under data/vector_memory/ (zero extra deps).
Chroma-compatible API (.add, .query, .similarity_search) so we can drop in real Chroma later.
Fully compliant with project.yaml + sandbox rules (all writes inside data/).
"""
from pathlib import Path
import json
import numpy as np
import requests
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime

class VectorMemory:
    def __init__(self, collection_name: str = "heuristic_routing", embedding_model: str = "nomic-embed-text"):
        self.data_dir = Path("data/vector_memory")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embeddings_path = self.data_dir / f"{collection_name}_embeddings.npy"
        self.metadata_path = self.data_dir / f"{collection_name}_metadata.json"
        self._load_or_init()
        print(f"✅ [VectorMemory] Chroma-style store ready — {len(self.metadata)} entries | model: {embedding_model}")

    def _load_or_init(self):
        if self.embeddings_path.exists():
            self.embeddings = np.load(self.embeddings_path)
        else:
            self.embeddings = np.empty((0, 384), dtype=np.float32)  # nomic-embed-text dim
        if self.metadata_path.exists():
            with open(self.metadata_path) as f:
                self.metadata = json.load(f)
        else:
            self.metadata = []

    def _save(self):
        np.save(self.embeddings_path, self.embeddings)
        with open(self.metadata_path, "w") as f:
            json.dump(self.metadata, f, indent=2)

    def _get_embedding(self, text: str) -> List[float]:
        try:
            resp = requests.post(
                "http://localhost:11434/api/embeddings",
                json={"model": self.embedding_model, "prompt": text},
                timeout=10
            )
            resp.raise_for_status()
            return resp.json()["embedding"]
        except Exception as e:
            print(f"⚠️ [VectorMemory] Ollama embedding fallback: {e}")
            return [0.0] * 384  # safe zero vector

    def add(self, documents: List[str], metadatas: Optional[List[Dict]] = None):
        """Chroma-style add — perfect for past focuses/queries."""
        if not documents:
            return
        if metadatas is None:
            metadatas = [{} for _ in documents]
        for doc, meta in zip(documents, metadatas):
            emb = self._get_embedding(doc)
            self.embeddings = np.vstack([self.embeddings, emb]) if self.embeddings.size else np.array([emb])
            meta["text"] = doc
            meta["timestamp"] = datetime.now().isoformat()
            self.metadata.append(meta)
        self._save()
        print(f"💾 [VectorMemory] Added {len(documents)} entries (total: {len(self.metadata)})")

    def query(self, query_text: str, n_results: int = 3, threshold: float = 0.75) -> List[Dict]:
        """Chroma-style query — returns top similar past focuses with score."""
        if len(self.embeddings) == 0:
            return []
        q_emb = np.array(self._get_embedding(query_text))
        # Cosine similarity (fast numpy)
        norms = np.linalg.norm(self.embeddings, axis=1)
        q_norm = np.linalg.norm(q_emb)
        if q_norm == 0 or np.any(norms == 0):
            return []
        sims = np.dot(self.embeddings, q_emb) / (norms * q_norm)
        top_idx = np.argsort(sims)[::-1][:n_results]
        results = []
        for i in top_idx:
            if sims[i] >= threshold:
                results.append({
                    "metadata": self.metadata[i],
                    "distance": float(1 - sims[i]),  # Chroma-style distance
                    "score": float(sims[i])
                })
        return results

    def similarity_search(self, query_text: str, k: int = 3) -> List[Dict]:
        """Alias for easy integration — returns full metadata + score."""
        return self.query(query_text, n_results=k)

# Global singleton
_vector_memory_instance: Optional[VectorMemory] = None
def get_vector_memory() -> VectorMemory:
    global _vector_memory_instance
    if _vector_memory_instance is None:
        _vector_memory_instance = VectorMemory()
    return _vector_memory_instance