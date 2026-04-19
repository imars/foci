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
    # + optional {content, active_form, owner, sub_project} for agent-written todos
    #   (per_concept_sub_projects §6.5 item 3 — Claude-Code-style todos).
    # status ∈ {"pending", "in_progress", "done"};  "completed" accepted as alias
    # on input and canonicalized to "done" so the on-disk vocabulary does not
    # fork. `text` and `content` mirror each other for back-compat: the legacy
    # UI reads `text`, the new writer API speaks `content`/`active_form`.
    # Intra-session work unit, separate from Focus contract and reflection journal.

    _TODO_STATUSES = ("pending", "in_progress", "done")

    @staticmethod
    def _canonical_status(status):
        # type: (Optional[str]) -> Optional[str]
        if status is None:
            return None
        if status == "completed":
            return "done"
        return status

    def list_todos(self, session_id):
        # type: (str) -> Optional[List[dict]]
        data = self._load()
        session = data["sessions"].get(session_id)
        if not session:
            return None
        return list(session.get("todos", []))

    def add_todo(self, session_id, text, status="pending"):
        # type: (str, str, str) -> Optional[dict]
        status = self._canonical_status(status) or "pending"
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
                canonical = self._canonical_status(status)
                if canonical is not None and canonical in self._TODO_STATUSES:
                    todo["status"] = canonical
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

    # --- Atomic full-list replace (Claude-Code-style writer API) ---
    #
    # Agents send the whole list each time; the store persists it. Invariants:
    #   - at most one todo may be status="in_progress"
    #   - each input must carry at least `content` (or legacy `text`)
    # Existing todos are matched by `id` so their `created_at` is preserved
    # across replaces; new todos get fresh ids. Returns the normalized list
    # (with both `text` and `content`/`active_form` populated), or None if
    # the session is missing. Raises ValueError if the invariant is violated.

    def replace_todos(self, session_id, todos, owner=""):
        # type: (str, list, str) -> Optional[List[dict]]
        if not isinstance(todos, list):
            raise ValueError("todos must be a list")
        in_progress = [t for t in todos if self._canonical_status(
            (t or {}).get("status")) == "in_progress"]
        if len(in_progress) > 1:
            raise ValueError(
                "at most one todo may be in_progress; got "
                f"{len(in_progress)}"
            )
        data = self._load()
        session = data["sessions"].get(session_id)
        if session is None:
            return None
        now = time.time()
        existing_by_id = {t["id"]: t for t in session.get("todos", [])}
        normalized = []  # type: List[dict]
        for raw in todos:
            if not isinstance(raw, dict):
                continue
            content = (raw.get("content") or raw.get("text") or "").strip()
            if not content:
                continue
            active_form = (raw.get("active_form") or content).strip()
            status = self._canonical_status(raw.get("status")) or "pending"
            if status not in self._TODO_STATUSES:
                status = "pending"
            todo_id = raw.get("id")
            if todo_id and todo_id in existing_by_id:
                prev = existing_by_id[todo_id]
                created_at = prev.get("created_at", now)
            else:
                todo_id = str(uuid.uuid4())[:8]
                created_at = now
            todo = {
                "id": todo_id,
                "text": content,
                "content": content,
                "active_form": active_form,
                "status": status,
                "created_at": created_at,
                "updated_at": now,
            }
            todo_owner = raw.get("owner") or owner or ""
            if todo_owner:
                todo["owner"] = todo_owner
            sub_project = raw.get("sub_project")
            if sub_project:
                todo["sub_project"] = sub_project
            normalized.append(todo)
        session["todos"] = normalized
        session["updated_at"] = now
        self._save(data)
        return list(normalized)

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
