"""WorkspaceStore — persistent store of target codebases Loki can work on.

Each workspace is either:
  * kind="local" — an absolute path to an existing git work tree. Stored
    as-is, never moved.
  * kind="git"   — a clone URL. Loki clones into
    <slate_data_dir>/workspaces/{id}/checkout on registration.

Auth for cloning/fetching/pushing piggy-backs on the host user's existing
`gh auth login` / SSH agent / `.gitconfig`. Loki never stores credentials.
"""
from __future__ import annotations

import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.skills.file_skill import get_file_skill


@dataclass
class Workspace:
    id: str
    name: str
    kind: str                   # "local" | "git"
    root: str                   # absolute path to the checkout
    origin: Optional[str] = None
    default_branch: str = "main"
    added_at: float = 0.0
    last_used_at: float = 0.0
    monitoring: Dict[str, Any] = field(default_factory=dict)
    tree_map: str = ""
    key_files_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "root": self.root,
            "origin": self.origin,
            "default_branch": self.default_branch,
            "added_at": self.added_at,
            "last_used_at": self.last_used_at,
            "monitoring": self.monitoring,
            "tree_map": self.tree_map,
            "key_files_summary": self.key_files_summary,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Workspace":
        return cls(
            id=data["id"],
            name=data.get("name") or data["id"],
            kind=data.get("kind") or "local",
            root=data["root"],
            origin=data.get("origin"),
            default_branch=data.get("default_branch") or "main",
            added_at=data.get("added_at") or 0.0,
            last_used_at=data.get("last_used_at") or 0.0,
            monitoring=data.get("monitoring") or {},
            tree_map=data.get("tree_map") or "",
            key_files_summary=data.get("key_files_summary") or "",
        )


def _run_git(args: List[str], cwd: Optional[Path] = None,
              timeout: int = 60) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} (cwd={cwd}) failed "
            f"(exit {result.returncode}):\n"
            f"  stderr: {result.stderr.strip()}\n"
            f"  stdout: {result.stdout.strip()}"
        )
    return result.stdout.strip()


def _detect_default_branch(root: Path) -> str:
    """Return the remote's default branch, or fall back to 'main'."""
    try:
        out = _run_git(
            ["symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
            cwd=root,
        )
        # e.g. "origin/main"
        if "/" in out:
            return out.split("/", 1)[1]
        return out
    except Exception:
        pass
    for candidate in ("main", "master", "trunk"):
        try:
            _run_git(["rev-parse", "--verify", candidate], cwd=root)
            return candidate
        except Exception:
            continue
    return "main"


class WorkspaceStore:
    _instance: Optional["WorkspaceStore"] = None

    def __new__(cls) -> "WorkspaceStore":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        from src.config.slate import slate_data_dir
        self._data_dir = str(slate_data_dir())
        self._filename = "workspaces.json"
        self.file_skill = get_file_skill()
        data = self.file_skill.read_json(self._filename, self._data_dir)
        if not data:
            self.file_skill.write_json(
                self._filename, {"workspaces": {}}, self._data_dir)
        print(
            f"[WorkspaceStore] initialized at "
            f"{self._data_dir}/{self._filename}")

    # ------------------------------------------------------------------ #
    # Load / save
    # ------------------------------------------------------------------ #

    def _load(self) -> Dict[str, Any]:
        data = self.file_skill.read_json(self._filename, self._data_dir)
        if not data or "workspaces" not in data:
            return {"workspaces": {}}
        return data

    def _save(self, data: Dict[str, Any]) -> None:
        self.file_skill.write_json(self._filename, data, self._data_dir)

    # ------------------------------------------------------------------ #
    # CRUD
    # ------------------------------------------------------------------ #

    def list(self) -> List[Dict[str, Any]]:
        data = self._load()
        items = [Workspace.from_dict(w).to_dict()
                  for w in data["workspaces"].values()]
        items.sort(key=lambda w: w["last_used_at"] or w["added_at"],
                   reverse=True)
        return items

    def get(self, workspace_id: str) -> Optional[Workspace]:
        data = self._load()
        raw = data["workspaces"].get(workspace_id)
        if not raw:
            return None
        return Workspace.from_dict(raw)

    def find_by_root(self, root: str) -> Optional[Workspace]:
        """Find workspace by resolved root path."""
        resolved = str(Path(root).resolve())
        data = self._load()
        for raw in data["workspaces"].values():
            if str(Path(raw.get("root", "")).resolve()) == resolved:
                return Workspace.from_dict(raw)
        return None

    def delete(self, workspace_id: str) -> bool:
        """Deregister a workspace. Files on disk are NOT removed."""
        data = self._load()
        if workspace_id not in data["workspaces"]:
            return False
        data["workspaces"].pop(workspace_id)
        self._save(data)
        return True

    def touch(self, workspace_id: str) -> None:
        data = self._load()
        raw = data["workspaces"].get(workspace_id)
        if not raw:
            return
        raw["last_used_at"] = time.time()
        self._save(data)

    def set_monitoring(self, workspace_id: str,
                        monitoring: Dict[str, Any]) -> None:
        data = self._load()
        raw = data["workspaces"].get(workspace_id)
        if not raw:
            return
        raw["monitoring"] = monitoring
        self._save(data)

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #

    def ingest(self, workspace_id: str, force: bool = False) -> None:
        """Run the three-layer codebase ingestion for a workspace.

        Layers 1+2 (tree map, key files) are always refreshed — they're
        cheap (<100ms). Layer 3 (vector index) is expensive, so it only
        runs if:
          - force=True (explicit reindex request)
          - No previous index exists (first bind)
          - Previous index failed

        Switching a session to an already-indexed workspace skips L3.
        """
        ws = self.get(workspace_id)
        if not ws:
            return
        root = Path(ws.root)

        from src.workspace.ingest import (
            build_tree_map,
            build_key_files_summary,
            index_workspace_sync,
        )

        # Detect whether the repo changed since last ingestion by
        # comparing HEAD sha. If it hasn't moved, L1+L2 can be
        # skipped too (they're cheap but no point if nothing changed).
        current_sha = ""
        try:
            current_sha = _run_git(
                ["rev-parse", "HEAD"], cwd=root, timeout=5)
        except Exception:
            pass
        last_sha = (ws.monitoring or {}).get("indexed_sha", "")
        repo_changed = (current_sha != last_sha) if current_sha else True

        # Layer 1+2: refresh only if repo changed or first time
        if repo_changed or not ws.tree_map:
            tree_map = build_tree_map(root)
            key_files = build_key_files_summary(root)

            data = self._load()
            raw = data["workspaces"].get(workspace_id)
            if raw:
                raw["tree_map"] = tree_map
                raw["key_files_summary"] = key_files
                self._save(data)

            print(
                f"📚 [WorkspaceStore] ingested L1+L2 for {workspace_id} "
                f"(tree={len(tree_map)} chars, "
                f"keys={len(key_files)} chars"
                f"{', repo changed' if last_sha else ', first run'})")
        else:
            print(
                f"📚 [WorkspaceStore] L1+L2 cached for {workspace_id} "
                f"(HEAD unchanged at {current_sha[:9]})")

        # Layer 3: skip if already indexed on disk AND repo hasn't
        # changed. Check the ChromaDB directory — it's the ground truth.
        if not force:
            from src.config.slate import slate_data_dir
            idx_dir = slate_data_dir() / "workspace_indexes" / workspace_id
            has_index_on_disk = (
                idx_dir.exists()
                and any(idx_dir.iterdir())
            )
            if has_index_on_disk and not repo_changed:
                # Reconcile monitoring if needed
                existing_status = (ws.monitoring or {}).get("index_status")
                if existing_status != "ready":
                    try:
                        from src.workspace.ingest import _get_ws_chroma
                        coll, _ef = _get_ws_chroma(workspace_id)
                        count = coll.count()
                        if count > 0:
                            ws_now = self.get(workspace_id)
                            mon = dict(ws_now.monitoring) if ws_now else {}
                            mon.update({
                                "index_status": "ready",
                                "total_chunks": count,
                                "indexed_sha": current_sha,
                            })
                            self.set_monitoring(workspace_id, mon)
                            print(
                                f"📚 [WorkspaceStore] L3 recovered from "
                                f"disk ({count} chunks)")
                    except Exception:
                        pass
                else:
                    print(
                        f"📚 [WorkspaceStore] L3 cached for "
                        f"{workspace_id} (HEAD unchanged)")
                return
            elif has_index_on_disk and repo_changed:
                print(
                    f"📚 [WorkspaceStore] L3 stale — repo moved from "
                    f"{last_sha[:9] or '?'} → {current_sha[:9]}, "
                    f"re-indexing")

        # Set pending status before launching thread
        ws_now = self.get(workspace_id)
        mon = dict(ws_now.monitoring) if ws_now else {}
        mon["index_status"] = "pending"
        self.set_monitoring(workspace_id, mon)

        # Background thread for the heavy embedding work
        # IMPORTANT: use set_monitoring() for all persistence —
        # doing _load() → _save() would race with the sync layer
        # and overwrite tree_map/key_files_summary.
        import threading
        def _bg_index():
            try:
                ws_bg = self.get(workspace_id)
                mon_bg = dict(ws_bg.monitoring) if ws_bg else {}
                mon_bg["index_status"] = "indexing"
                self.set_monitoring(workspace_id, mon_bg)

                def _on_progress(files_done, files_total, chunks):
                    ws_p = self.get(workspace_id)
                    mon_p = dict(ws_p.monitoring) if ws_p else {}
                    mon_p.update({
                        "index_status": "indexing",
                        "indexed_files": files_done,
                        "total_files": files_total,
                        "total_chunks": chunks,
                    })
                    self.set_monitoring(workspace_id, mon_p)

                result = index_workspace_sync(
                    workspace_id, root,
                    progress_callback=_on_progress)
                # Store the SHA we indexed at so future calls can
                # detect whether the repo has changed.
                result["indexed_sha"] = current_sha

                ws_bg2 = self.get(workspace_id)
                mon_bg2 = dict(ws_bg2.monitoring) if ws_bg2 else {}
                mon_bg2.update(result)
                self.set_monitoring(workspace_id, mon_bg2)
            except Exception as e:
                import sys, traceback
                sys.stdout.write(
                    f"⚠️ [WorkspaceStore] background index failed: {e}\n")
                traceback.print_exc()
                sys.stdout.flush()
                try:
                    ws_bg3 = self.get(workspace_id)
                    mon_bg3 = dict(ws_bg3.monitoring) if ws_bg3 else {}
                    mon_bg3.update({
                        "index_status": "failed",
                        "error": str(e),
                    })
                    self.set_monitoring(workspace_id, mon_bg3)
                except Exception:
                    pass

        t = threading.Thread(target=_bg_index, daemon=True)
        t.start()

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #

    def register_local(self, path: str,
                        name: Optional[str] = None) -> Workspace:
        """Register an already-existing local git repo as a workspace."""
        p = Path(path).expanduser().resolve()
        if not p.is_absolute():
            raise ValueError(f"workspace path must be absolute, got {path}")
        if not p.exists():
            raise ValueError(f"workspace path does not exist: {p}")
        try:
            out = _run_git(
                ["rev-parse", "--is-inside-work-tree"], cwd=p, timeout=10)
        except Exception as e:
            raise ValueError(
                f"{p} is not a git work tree: {e}")
        if out.strip() != "true":
            raise ValueError(f"{p} is not a git work tree")

        default_branch = _detect_default_branch(p)
        origin: Optional[str] = None
        try:
            origin = _run_git(
                ["config", "--get", "remote.origin.url"], cwd=p, timeout=10)
        except Exception:
            origin = None

        ws_id = "ws-" + uuid.uuid4().hex[:8]
        ws = Workspace(
            id=ws_id,
            name=name or p.name,
            kind="local",
            root=str(p),
            origin=origin,
            default_branch=default_branch,
            added_at=time.time(),
            last_used_at=time.time(),
        )
        data = self._load()
        data["workspaces"][ws_id] = ws.to_dict()
        self._save(data)
        print(
            f"[WorkspaceStore] registered local workspace "
            f"{ws_id} → {p} (branch={default_branch})")
        self.ingest(ws_id)
        return ws

    def register_git(self, url: str,
                      name: Optional[str] = None) -> Workspace:
        """Clone a git URL into the slate workspaces dir and register it."""
        if not url or not url.strip():
            raise ValueError("git url is required")
        from src.config.slate import slate_data_dir
        ws_id = "ws-" + uuid.uuid4().hex[:8]
        # Derive a human name from the URL if none supplied
        derived_name = name
        if not derived_name:
            tail = url.rstrip("/").rsplit("/", 1)[-1]
            if tail.endswith(".git"):
                tail = tail[:-4]
            derived_name = tail or ws_id

        workspaces_root = (slate_data_dir() / "workspaces" / ws_id).resolve()
        workspaces_root.mkdir(parents=True, exist_ok=True)
        checkout = workspaces_root / "checkout"

        print(f"[WorkspaceStore] cloning {url} → {checkout}")
        _run_git(
            ["clone", url, str(checkout)],
            cwd=None,
            timeout=600,
        )
        default_branch = _detect_default_branch(checkout)

        ws = Workspace(
            id=ws_id,
            name=derived_name,
            kind="git",
            root=str(checkout),
            origin=url,
            default_branch=default_branch,
            added_at=time.time(),
            last_used_at=time.time(),
        )
        data = self._load()
        data["workspaces"][ws_id] = ws.to_dict()
        self._save(data)
        print(
            f"[WorkspaceStore] registered cloned workspace "
            f"{ws_id} → {checkout} (branch={default_branch})")
        self.ingest(ws_id)
        return ws


_store_instance: Optional[WorkspaceStore] = None


def get_workspace_store() -> WorkspaceStore:
    global _store_instance
    if _store_instance is None:
        _store_instance = WorkspaceStore()
    return _store_instance
