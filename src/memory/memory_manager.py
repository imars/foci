# src/memory/memory_manager.py
"""
MemoryManager

Advanced memory system for UnifiedOrchestrator.
Supports layered memory (Working, Episodic, Semantic).
Uses existing vector store for semantic retrieval.

Adversarial fixes: input sanitization (XSS prevention), improved consolidation.
"""
from typing import Dict, Any, List, Optional
import hashlib
import time
import html  # Adversarial fix: sanitization

try:
    # Assume project uses Chroma or similar
    from src.memory.vector_store import get_vector_store
except ImportError:
    get_vector_store = None


def _sanitize(value: Any) -> str:
    """Sanitize input to prevent injection/XSS (adversarial fix)."""
    return html.escape(str(value))


class MemoryManager:
    def __init__(self):
        self.working_memory: Dict[str, Any] = {}
        self.episodic_memory: List[Dict] = []  # Recent interactions
        self.vector_store = get_vector_store() if get_vector_store else None
        print("[MemoryManager] Initialized")

    def add_memory(self, key: str, value: Any, memory_type: str = "episodic"):
        """Add to working or episodic memory."""
        sanitized_value = _sanitize(value)
        if memory_type == "working":
            self.working_memory[key] = sanitized_value
        else:
            entry = {
                "id": hashlib.md5(f"{key}{time.time()}".encode()).hexdigest()[:12],
                "key": _sanitize(key),
                "value": sanitized_value,
                "timestamp": time.time(),
                "type": memory_type
            }
            self.episodic_memory.append(entry)

            # Add to vector store if available
            if self.vector_store:
                try:
                    self.vector_store.add(
                        documents=[sanitized_value],
                        metadatas=[{"key": _sanitize(key), "type": memory_type}],
                        ids=[entry["id"]]
                    )
                except Exception as e:
                    print(f"[MemoryManager] Vector store error: {e}")

    def search_semantic(self, query: str, top_k: int = 5) -> List[Dict]:
        """Semantic search using vector store."""
        if not self.vector_store:
            return []

        try:
            results = self.vector_store.query(
                query_texts=[_sanitize(query)],
                n_results=top_k
            )
            return [
                {
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {}
                }
                for i in range(len(results["ids"][0]))
            ]
        except Exception as e:
            print(f"[MemoryManager] Semantic search error: {e}")
            return []

    def get_relevant_context(self, query: str, max_items: int = 5) -> Dict[str, Any]:
        """Get relevant memories for current query."""
        semantic_results = self.search_semantic(query, top_k=max_items)

        # Combine with recent episodic memory
        recent = self.episodic_memory[-max_items:]

        return {
            "semantic": semantic_results,
            "recent_episodic": recent,
            "working": self.working_memory
        }

    def consolidate_memory(self):
        """Improved consolidation: summarize old episodic memory (adversarial fix)."""
        if len(self.episodic_memory) > 20:
            old = self.episodic_memory[:-10]
            self.episodic_memory = self.episodic_memory[-10:]

            # Better summary (adversarial fix)
            summary_text = f"Consolidated {len(old)} interactions: {', '.join([str(e.get('key', ''))[:20] for e in old[:3]])}..."
            summary = {
                "type": "consolidated",
                "summary": _sanitize(summary_text),
                "timestamp": time.time(),
                "count": len(old)
            }
            self.episodic_memory.insert(0, summary)

    def clear_working_memory(self):
        self.working_memory.clear()


# Singleton
_memory_manager = None

def get_memory_manager() -> MemoryManager:
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager()
    return _memory_manager