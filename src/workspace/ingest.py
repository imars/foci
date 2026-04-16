"""Workspace codebase ingestion — three-layer context for the pipeline.

Layer 1: File tree map (sync, <100ms)
Layer 2: Key file summaries (sync, reads a handful of files)
Layer 3: Vector index (async background, embeds all source chunks)

All three fire on workspace bind. Layers 1+2 are stored on the Workspace
object and injected into every task's AgentState. Layer 3 is queried at
coder time for relevant code snippets.
"""
from __future__ import annotations

import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


# ------------------------------------------------------------------ #
# Constants
# ------------------------------------------------------------------ #

SOURCE_EXTENSIONS = {
    ".py", ".js", ".ts", ".rs", ".go", ".java", ".rb", ".c", ".cpp",
    ".h", ".hpp", ".svelte", ".vue", ".jsx", ".tsx", ".md", ".yaml",
    ".yml", ".toml", ".json", ".sql", ".sh", ".css", ".scss", ".html",
    ".swift", ".kt", ".scala", ".zig", ".lua", ".ex", ".exs", ".clj",
}

KEY_FILES = [
    "README.md", "README.rst", "README.txt", "README",
    "package.json", "Cargo.toml", "pyproject.toml", "setup.py",
    "setup.cfg", "go.mod", "requirements.txt", "Gemfile", "pom.xml",
    "build.gradle", "Makefile", "CMakeLists.txt", "docker-compose.yml",
    "Dockerfile", ".gitignore",
]

TREE_MAX_CHARS = 2000
KEY_FILES_MAX_CHARS = 3000
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 100


# ------------------------------------------------------------------ #
# Layer 1: File tree map
# ------------------------------------------------------------------ #

def build_tree_map(root: Path, max_chars: int = TREE_MAX_CHARS) -> str:
    """Build a condensed directory tree from git ls-files.

    Returns a string like:
        src/
          main.py (2.1kb)
          utils.py (800b)
          models/
            user.py (1.5kb)
        tests/ (12 files)
        README.md (3.2kb)
    """
    try:
        out = subprocess.run(
            ["git", "ls-files"],
            cwd=str(root),
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return "(could not list files)"
        files = [f for f in out.stdout.strip().splitlines() if f]
    except Exception as e:
        return f"(tree map failed: {e})"

    if not files:
        return "(empty repository)"

    # Build a nested dict for the tree
    tree: Dict[str, Any] = {}
    file_sizes: Dict[str, int] = {}
    for rel in files:
        try:
            size = (root / rel).stat().st_size
        except Exception:
            size = 0
        file_sizes[rel] = size
        parts = rel.split("/")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part + "/", {})
        node[parts[-1]] = size

    def _fmt_size(b: int) -> str:
        if b < 1024:
            return f"{b}b"
        if b < 1024 * 1024:
            return f"{b / 1024:.1f}kb"
        return f"{b / (1024 * 1024):.1f}mb"

    lines: List[str] = []

    def _render(node: dict, prefix: str, depth: int) -> None:
        if len("\n".join(lines)) > max_chars - 200:
            lines.append(f"{prefix}... (truncated)")
            return
        items = sorted(node.items(), key=lambda kv: (
            not isinstance(kv[1], dict), kv[0]))
        for name, val in items:
            if isinstance(val, dict):
                # Directory — count children
                child_count = sum(
                    1 for _ in _walk_flat(val))
                if depth >= 3 and child_count > 5:
                    lines.append(
                        f"{prefix}{name} ({child_count} files)")
                else:
                    lines.append(f"{prefix}{name}")
                    _render(val, prefix + "  ", depth + 1)
            else:
                lines.append(f"{prefix}{name} ({_fmt_size(val)})")

    def _walk_flat(node: dict):
        for v in node.values():
            if isinstance(v, dict):
                yield from _walk_flat(v)
            else:
                yield v

    _render(tree, "", 0)
    result = "\n".join(lines)
    if len(result) > max_chars:
        result = result[:max_chars - 20] + "\n... (truncated)"
    return result


# ------------------------------------------------------------------ #
# Layer 2: Key file summaries
# ------------------------------------------------------------------ #

def build_key_files_summary(
    root: Path, max_chars: int = KEY_FILES_MAX_CHARS
) -> str:
    """Read well-known project files and return a structured summary."""
    sections: List[str] = []
    budget = max_chars

    for name in KEY_FILES:
        path = root / name
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if not content.strip():
            continue

        # README gets more space; config files get less
        if name.upper().startswith("README"):
            limit = 500
        elif name in (".gitignore",):
            limit = 200
        else:
            limit = 400

        snippet = content[:limit]
        if len(content) > limit:
            snippet += "\n... (truncated)"
        block = f"=== {name} ===\n{snippet}"

        if len(block) > budget - 50:
            break
        sections.append(block)
        budget -= len(block)

    if not sections:
        return "(no key project files found)"
    return "\n\n".join(sections)


# ------------------------------------------------------------------ #
# Layer 3: Vector index
# ------------------------------------------------------------------ #

def _chunk_file(content: str, chunk_size: int = CHUNK_SIZE,
                overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split file content into overlapping chunks."""
    if len(content) <= chunk_size:
        return [content] if content.strip() else []
    chunks = []
    start = 0
    while start < len(content):
        end = start + chunk_size
        chunk = content[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - overlap
    return chunks


def _is_source_file(rel_path: str) -> bool:
    """Return True if the file extension is in SOURCE_EXTENSIONS."""
    return Path(rel_path).suffix.lower() in SOURCE_EXTENSIONS


def delete_workspace_index(ws_id: str) -> None:
    """Delete the ChromaDB directory for a workspace's vector index."""
    import shutil
    from src.config.slate import slate_data_dir

    db_dir = slate_data_dir() / "workspace_indexes" / ws_id
    if db_dir.exists():
        shutil.rmtree(db_dir, ignore_errors=True)
        print(f"🗑️ [Ingest] Deleted index for workspace {ws_id}")


def _get_ws_chroma(ws_id: str):
    """Get an ISOLATED ChromaDB client + collection for a workspace.

    Each workspace gets its own directory under
    data/workspace_indexes/{ws_id}/ to avoid sqlite lock contention
    with the server's main vector_memory database.

    Includes corruption recovery — if the DB is unreadable, wipes
    and recreates it (same pattern as VectorMemory).
    """
    import shutil
    import chromadb
    from src.config.slate import slate_data_dir

    db_dir = slate_data_dir() / "workspace_indexes" / ws_id
    db_dir.mkdir(parents=True, exist_ok=True)

    def _try_open(path):
        client = chromadb.PersistentClient(path=str(path))
        collection = client.get_or_create_collection(
            name="source",
            metadata={"hnsw:space": "cosine"},
        )
        return collection, client

    try:
        collection, client = _try_open(db_dir)
        return collection, client
    except Exception as e:
        print(
            f"⚠️ [Ingest] ChromaDB corrupt for {ws_id} "
            f"({type(e).__name__}: {e}) — recreating")

    # Recovery: wipe and create at a fresh path, then rename.
    # ChromaDB caches PersistentClient per path, so reusing the
    # same path after rmtree fails because the old client is
    # still cached with the corrupt state.
    recovery_dir = db_dir.parent / f"{ws_id}_recovery"
    shutil.rmtree(recovery_dir, ignore_errors=True)
    recovery_dir.mkdir(parents=True, exist_ok=True)
    collection, client = _try_open(recovery_dir)
    # Swap: remove corrupt, move recovery into place
    shutil.rmtree(db_dir, ignore_errors=True)
    recovery_dir.rename(db_dir)
    print(f"✅ [Ingest] Recovered ChromaDB for {ws_id}")
    return collection, client


def index_workspace_sync(ws_id: str, root: Path,
                          progress_callback=None) -> Dict[str, Any]:
    """Synchronous workspace indexer — called from a thread.

    Each workspace gets its own ChromaDB directory to avoid corrupting
    the server's main vector_memory database.

    progress_callback(indexed_files, total_files, chunks_stored) is
    called after each batch flush so the caller can update monitoring
    with intermediate progress.
    """
    try:
        out = subprocess.run(
            ["git", "ls-files"],
            cwd=str(root),
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return {"index_status": "failed",
                    "error": f"git ls-files failed: {out.stderr}"}
        all_files = [f for f in out.stdout.strip().splitlines() if f]
    except Exception as e:
        return {"index_status": "failed", "error": str(e)}

    source_files = [f for f in all_files if _is_source_file(f)]
    if not source_files:
        return {"index_status": "ready", "indexed_files": 0,
                "total_chunks": 0, "indexed_at": time.time()}

    try:
        collection, _ef = _get_ws_chroma(ws_id)
    except Exception as e:
        return {"index_status": "failed",
                "error": f"ChromaDB init failed: {e}"}

    # Build a set of existing chunk IDs so we can skip already-indexed
    # chunks (incremental fix-up instead of full wipe+rebuild).
    existing_ids: set = set()
    try:
        existing = collection.get()
        existing_ids = set(existing["ids"]) if existing["ids"] else set()
    except Exception:
        pass

    indexed = 0
    skipped = 0
    total_new = 0

    for rel_path in source_files:
        abs_path = root / rel_path
        try:
            content = abs_path.read_text(
                encoding="utf-8", errors="replace")
        except Exception:
            indexed += 1
            continue
        if not content.strip() or len(content) < 20:
            indexed += 1
            continue

        chunks = _chunk_file(content)

        # Collect new chunks for this file
        file_docs: List[str] = []
        file_metas: List[Dict] = []
        file_ids: List[str] = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{ws_id}:{rel_path}:{i}"
            if chunk_id in existing_ids:
                skipped += 1
                continue
            file_docs.append(f"# {rel_path}\n{chunk}")
            file_metas.append({
                "workspace_id": ws_id,
                "file_path": rel_path,
                "chunk_index": i,
                "total_chunks": len(chunks),
            })
            file_ids.append(chunk_id)

        # Flush per-file (isolates failures to one file)
        if file_docs:
            try:
                _flush_batch(collection, file_docs, file_metas, file_ids)
                total_new += len(file_docs)
            except Exception as e:
                print(f"⚠️ [Ingest] failed on {rel_path}: {e}")

        indexed += 1

        # Progress update every 5 files
        if indexed % 5 == 0 and progress_callback:
            try:
                progress_callback(
                    indexed, len(source_files), collection.count())
            except Exception:
                pass

    if skipped:
        print(
            f"📚 [Ingest] Skipped {skipped} cached chunks, "
            f"embedded {total_new} new")

    # Prune stale chunks — files deleted/renamed since last index.
    # Build the set of valid IDs from this run and remove any existing
    # IDs that aren't in it.
    # chunk ID format: {ws_id}:{rel_path}:{chunk_idx}
    # ws_id contains a hyphen (ws-abc12345), so split on ":" from the
    # right to isolate the chunk_idx, then everything before the last
    # ":" is the file prefix.
    valid_prefixes = {f"{ws_id}:{rel}" for rel in source_files}
    stale_ids = [
        eid for eid in existing_ids
        if eid.rsplit(":", 1)[0] not in valid_prefixes
    ]
    if stale_ids:
        try:
            # Delete in batches to avoid oversized requests
            for i in range(0, len(stale_ids), 100):
                collection.delete(ids=stale_ids[i:i + 100])
            print(f"🗑️ [Ingest] Pruned {len(stale_ids)} stale chunks")
        except Exception as e:
            print(f"⚠️ [Ingest] Prune failed: {e}")

    total_chunks = collection.count()
    result = {
        "index_status": "ready",
        "indexed_files": indexed,
        "total_chunks": total_chunks,
        "indexed_at": time.time(),
        "embed_provider": _get_embed_provider(),
    }
    print(
        f"📚 [Ingest] Indexed {indexed} files "
        f"({total_chunks} chunks) for workspace {ws_id}")
    return result


def _get_embed_provider() -> str:
    """Return 'openrouter' if OPENROUTER_API_KEY is set, else 'ollama'."""
    import os
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    return "ollama"


def _embed_one(text: str, provider: Optional[str] = None) -> Optional[List[float]]:
    """Embed a single text. Supports Ollama (local) and OpenRouter (cloud)."""
    import os
    import requests

    if provider is None:
        provider = _get_embed_provider()

    try:
        if provider == "openrouter":
            key = os.environ.get("OPENROUTER_API_KEY", "")
            resp = requests.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "openai/text-embedding-3-small",
                    "input": text,
                },
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                return data["data"][0]["embedding"]
            else:
                print(
                    f"⚠️ [Embed] OpenRouter {resp.status_code}: "
                    f"{resp.text[:100]}")
        else:
            resp = requests.post(
                "http://localhost:11434/api/embeddings",
                json={"model": "mxbai-embed-large", "prompt": text},
                timeout=60,
            )
            if resp.status_code == 200:
                return resp.json().get("embedding")
    except requests.exceptions.Timeout:
        print(f"⚠️ [Embed] {provider} timeout")
    except Exception as e:
        print(f"⚠️ [Embed] {provider} error: {e}")
    return None


def _embed_batch_openrouter(texts: List[str]) -> List[Optional[List[float]]]:
    """Batch embed via OpenRouter (supports up to 2048 inputs)."""
    import os
    import requests

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        return [None] * len(texts)
    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/embeddings",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "openai/text-embedding-3-small",
                "input": texts,
            },
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            # Sort by index to match input order
            sorted_embs = sorted(data["data"], key=lambda d: d["index"])
            return [e["embedding"] for e in sorted_embs]
        else:
            print(
                f"⚠️ [Embed] OpenRouter batch {resp.status_code}: "
                f"{resp.text[:100]}")
    except Exception as e:
        print(f"⚠️ [Embed] OpenRouter batch error: {e}")
    return [None] * len(texts)


def _flush_batch(collection, docs, metas, ids):
    """Embed docs then store with pre-computed embeddings.

    Uses OpenRouter batch API when available (fast — entire batch in
    one call). Falls back to Ollama one-at-a-time.
    """
    import sys
    from datetime import datetime
    ts = datetime.now().isoformat()

    provider = _get_embed_provider()

    # OpenRouter: batch embed in one API call
    if provider == "openrouter":
        all_embs = _embed_batch_openrouter(docs)
        embeddings = []
        valid_docs, valid_metas, valid_ids = [], [], []
        for doc, meta, doc_id, emb in zip(docs, metas, ids, all_embs):
            if emb is None:
                continue
            meta["text"] = doc
            meta["timestamp"] = ts
            embeddings.append(emb)
            valid_docs.append(doc)
            valid_metas.append(meta)
            valid_ids.append(doc_id)
    else:
        # Ollama: one at a time
        embeddings = []
        valid_docs, valid_metas, valid_ids = [], [], []
        for doc, meta, doc_id in zip(docs, metas, ids):
            emb = _embed_one(doc, provider="ollama")
            if emb is None:
                sys.stdout.write(
                    f"⚠️ [Ingest] embed failed: {doc_id}\n")
                sys.stdout.flush()
                continue
            meta["text"] = doc
            meta["timestamp"] = ts
            embeddings.append(emb)
            valid_docs.append(doc)
            valid_metas.append(meta)
            valid_ids.append(doc_id)

    if not valid_docs:
        return

    try:
        collection.add(
            documents=valid_docs,
            metadatas=valid_metas,
            ids=valid_ids,
            embeddings=embeddings,
        )
    except Exception as e:
        # Use sys.stdout.write for background thread visibility
        sys.stdout.write(f"⚠️ [Ingest] batch write failed: {e}\n")
        sys.stdout.flush()


def query_workspace_index(
    ws_id: str, query: str, n_results: int = 5,
    threshold: float = 0.3,
    embed_provider: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query the workspace's vector index for relevant code chunks.

    Embeds the query with the same provider used for indexing, then
    queries ChromaDB by embedding (not by text) to avoid dimension
    mismatches between Ollama and OpenRouter embeddings.

    embed_provider overrides auto-detection — pass the value stored
    in monitoring["embed_provider"] to guarantee dimension match.

    Returns [] if the index doesn't exist or is empty.
    """
    try:
        collection, _client = _get_ws_chroma(ws_id)
    except Exception:
        return []

    if collection.count() == 0:
        return []

    # Embed the query with the same provider used for indexing
    provider = embed_provider or _get_embed_provider()
    query_emb = _embed_one(query, provider=provider)
    if query_emb is None:
        return []

    try:
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=n_results,
            include=["metadatas", "distances"],
        )
    except Exception as e:
        print(f"⚠️ [Ingest] query failed: {e}")
        return []

    out = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        score = 1 - distance
        if score < threshold:
            continue
        meta = results["metadatas"][0][i]
        out.append({
            "file_path": meta.get("file_path", "?"),
            "chunk_index": meta.get("chunk_index", 0),
            "text": meta.get("text", ""),
            "score": float(score),
        })
    return out


def format_workspace_context(
    tree_map: Optional[str],
    key_files_summary: Optional[str],
    ws_name: str = "",
) -> str:
    """Format the WORKSPACE CONTEXT block for injection into task_msg."""
    parts = []
    header = f"WORKSPACE CONTEXT (target repo: {ws_name}):" if ws_name else "WORKSPACE CONTEXT:"
    parts.append(header)

    if tree_map:
        parts.append(f"\nFILE TREE:\n{tree_map}")
    if key_files_summary:
        parts.append(f"\nKEY FILES:\n{key_files_summary}")

    return "\n".join(parts)


def format_related_code(results: List[Dict[str, Any]]) -> str:
    """Format vector search results as a RELATED CODE block."""
    if not results:
        return ""
    parts = ["RELATED CODE (from workspace index):"]
    for r in results:
        path = r.get("file_path", "?")
        score = r.get("score", 0)
        text = r.get("text", "")
        # Strip the "# filepath\n" prefix we added during indexing
        if text.startswith("# ") and "\n" in text:
            text = text.split("\n", 1)[1]
        parts.append(f"\n--- {path} (score {score:.2f}) ---\n{text}")
    return "\n".join(parts)
