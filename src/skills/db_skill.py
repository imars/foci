# src/skills/db_skill.py
"""
DbSkill — Centralized DB operations for Researcher swarm
Hybrid vector (DB truth + fast pickle + snapshots). 
NEW: smart gated methods + relevance scoring for efficiency.
All agents MUST route through here. Aggressive persistence only for high-value data.
"""
from pathlib import Path
import sqlite3
import pickle
import numpy as np
from typing import Optional, Any, Dict, List, Tuple
from datetime import datetime
from src.skills.file_skill import get_file_skill

class DbSkill:
    """Singleton — smart & efficient."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        from src.config.slate import slate_out_dir
        out = slate_out_dir()
        self.DB_PATH = out / "data" / "research.db"
        self.INDEX_PATH = out / "data" / "vector_index.pkl"
        self.file_skill = get_file_skill()
        self.file_skill.ensure_dir(str(out / "data"))
        self._init_db()
        self._load_or_create_index()
        print("✅ [DbSkill] Initialized — hybrid vector + smart gated persistence")

    def _init_db(self):
        conn = sqlite3.connect(self.DB_PATH)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY, timestamp TEXT, source TEXT, content TEXT, topic TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS facts (id INTEGER PRIMARY KEY, subject TEXT, predicate TEXT, object TEXT, confidence REAL, provenance TEXT, timestamp TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS embeddings (id INTEGER PRIMARY KEY, chunk_id TEXT, text TEXT, vector BLOB, source TEXT, timestamp TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS vector_snapshots (id INTEGER PRIMARY KEY, timestamp TEXT, index_state BLOB, description TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS llm_intermediates (id INTEGER PRIMARY KEY, timestamp TEXT, prompt TEXT, response TEXT, topic TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS critic_notes (id INTEGER PRIMARY KEY, timestamp TEXT, note TEXT, confidence REAL, topic TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS tool_responses (id INTEGER PRIMARY KEY, timestamp TEXT, tool_name TEXT, input TEXT, output TEXT, topic TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS research_log (id INTEGER PRIMARY KEY, timestamp TEXT, query TEXT, report_id TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS sources (id INTEGER PRIMARY KEY, timestamp TEXT, url TEXT, content TEXT, topic TEXT)''')
        conn.commit()
        conn.close()

    def _load_or_create_index(self):
        if self.INDEX_PATH.exists():
            with open(self.INDEX_PATH, "rb") as f:
                self.index = pickle.load(f)
        else:
            self.index = {"vectors": [], "texts": [], "ids": []}
            self._save_index()

    def _save_index(self):
        with open(self.INDEX_PATH, "wb") as f:
            pickle.dump(self.index, f)

    def log_conversation(self, content: str, source: str = "researcher", topic: str = ""):
        self._execute("INSERT INTO conversations (timestamp, source, content, topic) VALUES (?, ?, ?, ?)",
                      (datetime.utcnow().isoformat(), source, content, topic))

    def add_fact(self, subject: str, predicate: str, object_: str, confidence: float, provenance: str):
        if confidence >= 60:  # smart gate
            self._execute("INSERT INTO facts (subject, predicate, object, confidence, provenance, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                          (subject, predicate, object_, confidence, provenance, datetime.utcnow().isoformat()))

    def store_embedding(self, chunk_id: str, text: str, vector: np.ndarray, source: str):
        vector_blob = vector.tobytes()
        self._execute("INSERT INTO embeddings (chunk_id, text, vector, source, timestamp) VALUES (?, ?, ?, ?, ?)",
                      (chunk_id, text, vector_blob, source, datetime.utcnow().isoformat()))
        self.index["vectors"].append(vector.tolist())
        self.index["texts"].append(text)
        self.index["ids"].append(chunk_id)
        self._save_index()

    def take_vector_snapshot(self, description: str = "post-research snapshot"):
        state_blob = pickle.dumps(self.index)
        self._execute("INSERT INTO vector_snapshots (timestamp, index_state, description) VALUES (?, ?, ?)",
                      (datetime.utcnow().isoformat(), state_blob, description))

    def log_llm_intermediate(self, prompt: str, response: str, topic: str = "", confidence: float = 70):
        if confidence >= 60:  # smart gate
            self._execute("INSERT INTO llm_intermediates (timestamp, prompt, response, topic) VALUES (?, ?, ?, ?)",
                          (datetime.utcnow().isoformat(), prompt, response, topic))

    def log_critic_note(self, note: str, confidence: float, topic: str = ""):
        if confidence >= 60:
            self._execute("INSERT INTO critic_notes (timestamp, note, confidence, topic) VALUES (?, ?, ?, ?)",
                          (datetime.utcnow().isoformat(), note, confidence, topic))

    def log_tool_response(self, tool_name: str, input_data: str, output: str, topic: str = "", relevance: float = 1.0):
        if relevance >= 0.5:  # smart gate
            self._execute("INSERT INTO tool_responses (timestamp, tool_name, input, output, topic) VALUES (?, ?, ?, ?, ?)",
                          (datetime.utcnow().isoformat(), tool_name, input_data, output, topic))

    def log_source(self, url: str, content: str, topic: str = ""):
        self._execute("INSERT INTO sources (timestamp, url, content, topic) VALUES (?, ?, ?, ?)",
                      (datetime.utcnow().isoformat(), url, content, topic))

    def _execute(self, sql: str, params: tuple):
        conn = sqlite3.connect(self.DB_PATH)
        conn.execute(sql, params)
        conn.commit()
        conn.close()

    def semantic_search(self, query_vector: np.ndarray, top_k: int = 5, min_score: float = 0.3) -> List[Dict]:
        """Smart gated retrieval — only returns if above threshold."""
        if not self.index["vectors"]:
            return []
        vectors = np.array(self.index["vectors"])
        similarities = np.dot(vectors, query_vector) / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector) + 1e-8)
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        results = [{"id": self.index["ids"][i], "text": self.index["texts"][i], "score": float(similarities[i])} for i in top_indices]
        return [r for r in results if r["score"] >= min_score]  # efficiency gate

    def get_db_stats(self) -> Dict:
        conn = sqlite3.connect(self.DB_PATH)
        c = conn.cursor()
        stats = {}
        for table in ["conversations", "facts", "embeddings", "vector_snapshots", "llm_intermediates", "critic_notes", "tool_responses"]:
            c.execute(f"SELECT COUNT(*) FROM {table}")
            stats[table] = c.fetchone()[0]
        conn.close()
        return stats

# Global singleton
_db_skill_instance = None
def get_db_skill() -> DbSkill:
    global _db_skill_instance
    if _db_skill_instance is None:
        _db_skill_instance = DbSkill()
    return _db_skill_instance