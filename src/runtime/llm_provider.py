    def get_embedder(self):
        """Return a local embedder optimized for speed and size using Ollama."""
        if not hasattr(self, '_embedder') or self._embedder is None:
            try:
                from langchain_community.embeddings import OllamaEmbeddings
                self._embedder = OllamaEmbeddings(
                    model="mahonzhang/all-MiniLM-L6-v2:latest",
                    base_url="http://localhost:11434"
                )
                print("[LLMProvider] Embedder ready: mahonzhang/all-MiniLM-L6-v2 (Ollama)")
            except Exception as e:
                print(f"[LLMProvider] Failed to load embedder: {e}")
                self._embedder = None
        return self._embedder