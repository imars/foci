# src/memory/session_store.py
"""SessionStore — persistent session management for Loki multi-session chat."""
import time
import uuid
from typing import Dict, List, Optional
from src.skills.file_skill import get_file_skill


class SessionStore:
    _instance = None  # type: Optional[SessionStore]

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        from src.config.slate import slate_data_dir
        self._data_dir = str(slate_data_dir())
        self._filename = "sessions.json"
        self.file_skill = get_file_skill()
        data = self.file_skill.read_json(self._filename, self._data_dir)
        if not data:
            self.file_skill.write_json(self._filename, {"next_index": 0, "sessions": {}}, self._data_dir)
        print(f"[SessionStore] initialized at {self._data_dir}/{self._filename}")

    def _load(self):
        # type: () -> dict
        data = self.file_skill.read_json(self._filename, self._data_dir)
        if not data or "sessions" not in data:
            return {"next_index": 0, "sessions": {}}
        return data

    def get_setting(self, key, default=None):
        """Read a persistent setting from the sessions data file."""
        data = self._load()
        return data.get("settings", {}).get(key, default)

    def set_setting(self, key, value):
        """Write a persistent setting to the sessions data file."""
        data = self._load()
        if "settings" not in data:
            data["settings"] = {}
        data["settings"][key] = value
        self._save(data)

    def _save(self, data):
        # type: (dict) -> None
        self.file_skill.write_json(self._filename, data, self._data_dir)

    def create(self, title="", workspace_id=None):
        # type: (str, Optional[str]) -> dict
        data = self._load()
        session_id = str(uuid.uuid4())[:8]
        now = time.time()
        index = data["next_index"]
        session = {
            "id": session_id,
            "index": index,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "events": [],
            "task_ids": [],
            "workspace_id": workspace_id,
            "pinned": False,
        }
        data["sessions"][session_id] = session
        data["next_index"] = index + 1
        self._save(data)
        return session

    def get(self, session_id):
        # type: (str) -> Optional[dict]
        data = self._load()
        return data["sessions"].get(session_id)

    def list(self):
        # type: () -> List[dict]
        data = self._load()
        sessions = list(data["sessions"].values())
        sessions.sort(key=lambda s: s["updated_at"], reverse=True)
        # Return without events for lightweight listing
        # Default pinned=False for sessions created before the field existed
        return [
            {**{k: v for k, v in s.items() if k != "events"}, "pinned": s.get("pinned", False)}
            for s in sessions
        ]

    def update(self, session_id, title=None, workspace_id=None,
                unset_workspace=False, pinned=None):
        # type: (str, Optional[str], Optional[str], bool, Optional[bool]) -> Optional[dict]
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        if title is not None:
            session["title"] = title
        if unset_workspace:
            session["workspace_id"] = None
        elif workspace_id is not None:
            session["workspace_id"] = workspace_id
        if pinned is not None:
            session["pinned"] = pinned
        session["updated_at"] = time.time()
        self._save(data)
        return session

    def delete(self, session_id):
        # type: (str) -> bool
        """Soft-delete: moves session to archived_sessions instead of destroying it."""
        data = self._load()
        if session_id not in data["sessions"]:
            return False
        session = data["sessions"].pop(session_id)
        session["deleted_at"] = time.time()
        if "archived_sessions" not in data:
            data["archived_sessions"] = {}
        data["archived_sessions"][session_id] = session
        self._save(data)
        # focus_015 inc.5: fire compaction on session-stop when configured.
        # Best-effort + background-threaded; never blocks the delete.
        try:
            from src.memory.simple_memory import get_memory
            get_memory().trigger_on_session_stop()
        except Exception:
            pass
        return True

    def append_events(self, session_id, events):
        # type: (str, List[dict]) -> bool
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return False
        existing = session.get("events", [])
        if len(events) >= len(existing):
            # Frontend has more or equal events — accept as source of truth
            session["events"] = events
        else:
            # Frontend has fewer events (e.g. page reload lost history).
            # Append only the new events (by timestamp) to preserve history.
            last_ts = existing[-1].get("timestamp", 0) if existing else 0
            new_events = [e for e in events if e.get("timestamp", 0) > last_ts]
            if new_events:
                session["events"] = existing + new_events
            # else: nothing new — keep existing, don't shrink
        session["updated_at"] = time.time()
        self._save(data)
        return True

    def add_task_id(self, session_id, task_id):
        # type: (str, str) -> None
        data = self._load()
        session = data["sessions"].get(session_id)
        if session and task_id not in session["task_ids"]:
            session["task_ids"].append(task_id)
            session["updated_at"] = time.time()
            self._save(data)

    # --- Per-session todo list (focus_011 increment 2) ---
    # Todo shape: {id, text, status, created_at, updated_at}
    # status ∈ {"pending", "in_progress", "done"}
    # Intra-session work unit, separate from Focus contract and reflection journal.

    _TODO_STATUSES = ("pending", "in_progress", "done")

    def list_todos(self, session_id):
        # type: (str) -> Optional[List[dict]]
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        return list(session.get("todos", []))

    def add_todo(self, session_id, text, status="pending"):
        # type: (str, str, str) -> Optional[dict]
        if status not in self._TODO_STATUSES:
            status = "pending"
        text = (text or "").strip()
        if not text:
            return None
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        now = time.time()
        todo = {
            "id": str(uuid.uuid4())[:8],
            "text": text,
            "status": status,
            "created_at": now,
            "updated_at": now,
        }
        todos = session.setdefault("todos", [])
        todos.append(todo)
        session["updated_at"] = now
        self._save(data)
        return todo

    def update_todo(self, session_id, todo_id, text=None, status=None):
        # type: (str, str, Optional[str], Optional[str]) -> Optional[dict]
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        todos = session.get("todos", [])
        for todo in todos:
            if todo["id"] == todo_id:
                if text is not None:
                    stripped = text.strip()
                    if stripped:
                        todo["text"] = stripped
                if status is not None and status in self._TODO_STATUSES:
                    todo["status"] = status
                todo["updated_at"] = time.time()
                session["updated_at"] = todo["updated_at"]
                self._save(data)
                return todo
        return None

    def delete_todo(self, session_id, todo_id):
        # type: (str, str) -> bool
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return False
        todos = session.get("todos", [])
        for i, todo in enumerate(todos):
            if todo["id"] == todo_id:
                todos.pop(i)
                session["updated_at"] = time.time()
                self._save(data)
                return True
        return False

    # --- Spawn-task chips (focus_014 increment 2) ---
    # Each chip is a proposed out-of-scope task the user can accept
    # (spinning an isolated worktree session) or dismiss. Analyst
    # normally proposes them; the UI calls accept/dismiss.

    _CHIP_STATUSES = ("pending", "accepted", "dismissed", "completed")

    def list_chips(self, session_id):
        # type: (str) -> Optional[List[dict]]
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        return list(session.get("chips", []))

    def add_chip(self, session_id, title, tldr, prompt):
        # type: (str, str, str, str) -> Optional[dict]
        title = (title or "").strip()
        tldr = (tldr or "").strip()
        prompt = (prompt or "").strip()
        if not title or not prompt:
            return None
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        now = time.time()
        chip = {
            "id": str(uuid.uuid4())[:8],
            "title": title[:60],
            "tldr": tldr[:240],
            "prompt": prompt,
            "status": "pending",
            "created_at": now,
            "updated_at": now,
            "accepted_branch": None,
            "accepted_session_id": None,
            "accepted_worktree": None,
        }
        session.setdefault("chips", []).append(chip)
        session["updated_at"] = now
        self._save(data)
        return chip

    def _update_chip(self, session_id, chip_id, **fields):
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        chips = session.get("chips", [])
        for chip in chips:
            if chip["id"] == chip_id:
                for k, v in fields.items():
                    chip[k] = v
                chip["updated_at"] = time.time()
                session["updated_at"] = chip["updated_at"]
                self._save(data)
                return chip
        return None

    def dismiss_chip(self, session_id, chip_id):
        return self._update_chip(session_id, chip_id, status="dismissed")

    def accept_chip(self, session_id, chip_id, *, branch, new_session_id,
                    worktree_path):
        return self._update_chip(
            session_id, chip_id,
            status="accepted",
            accepted_branch=str(branch),
            accepted_session_id=str(new_session_id),
            accepted_worktree=str(worktree_path),
        )

    def mark_chip_completed(self, session_id, chip_id):
        return self._update_chip(session_id, chip_id, status="completed")

    def mark_chip_failed(self, session_id, chip_id):
        return self._update_chip(session_id, chip_id, status="failed")

    # --- Chip ↔ spawned-session reverse lookup (focus_015 inc.4) ---
    # On chip accept we stamp `parent_chip_ref` on the newly-created
    # spawned session. When that session's pipeline fires task_complete,
    # runtime_wrapper consults this ref to transition the parent chip
    # automatically.

    def set_parent_chip_ref(self, spawned_session_id, parent_session_id,
                              chip_id):
        # type: (str, str, str) -> bool
        data = self._load()
        session = data["sessions"].get(spawned_session_id)
        if not session:
            return False
        session["parent_chip_ref"] = {
            "session_id": parent_session_id,
            "chip_id": chip_id,
        }
        session["updated_at"] = time.time()
        self._save(data)
        return True

    def get_parent_chip_ref(self, spawned_session_id):
        # type: (str) -> Optional[dict]
        data = self._load()
        session = data["sessions"].get(spawned_session_id)
        if not session:
            return None
        return session.get("parent_chip_ref")

    # --- Persisted permission decisions (focus_015 inc.6) ---
    # Scoped strictly per-session so a "remember" never leaks across
    # sessions. Stored as: session["permission_decisions"] = {
    #   "skill.action": "allow" | "deny",
    # }.

    def set_permission_decision(self, session_id, skill, action, decision):
        # type: (str, str, str, str) -> bool
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return False
        decisions = session.setdefault("permission_decisions", {})
        decisions[f"{skill}.{action}"] = decision
        session["updated_at"] = time.time()
        self._save(data)
        return True

    def get_permission_decision(self, session_id, skill, action):
        # type: (str, str, str) -> Optional[str]
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        decisions = session.get("permission_decisions") or {}
        return decisions.get(f"{skill}.{action}")

    def clear_permission_decisions(self, session_id):
        # type: (str) -> bool
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return False
        session["permission_decisions"] = {}
        session["updated_at"] = time.time()
        self._save(data)
        return True


_store_instance = None  # type: Optional[SessionStore]


def get_session_store():
    # type: () -> SessionStore
    global _store_instance
    if _store_instance is None:
        _store_instance = SessionStore()
    return _store_instance
