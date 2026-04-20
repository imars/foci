"""SkillRegistry — deferred skill schemas (focus_012 increment 1).

Claude Code's ToolSearch pattern for Foci: agents no longer need to carry a
verbose description of every skill in their system prompt. Instead we ship a
compact index ("name: one-line description") and let agents fetch a fuller
schema on demand when they actually plan to invoke a skill.

Default behaviour is unchanged — `skills.eager_load=true` in config keeps the
existing system-prompt text untouched. When flipped to false, agents that
consume the registry substitute the MCP/skills boilerplate with the compact
index. This is strictly additive: no existing skill or agent method is
renamed or removed, and agents that don't consult the registry are not
affected at all.

Schema text is composed from data the skill already advertises (module,
class name, method docstrings) so there is no separate registry to keep in
sync with skill code.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class SkillEntry:
    """One skill in the registry.

    `description` is the compact one-liner used in the index. `loader`
    is a zero-arg callable that returns the fully-instantiated skill —
    invoked lazily so a dormant registry is cheap.
    """
    name: str
    description: str
    loader: Callable[[], object]
    tags: List[str] = field(default_factory=list)

    # Filled on first schema() call, then cached.
    _schema_cache: Optional[str] = field(default=None, repr=False)


class SkillRegistry:
    """Process-wide singleton for skill discovery.

    Agents call `index_text()` to get a compact, promptable list of skills,
    and `schema_text(names=[...])` to fetch detailed schemas only for the
    skills they actually plan to invoke this turn.
    """

    _instance: Optional["SkillRegistry"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._entries: Dict[str, SkillEntry] = {}
        self._initialised_from_builtins = False

    @classmethod
    def get(cls) -> "SkillRegistry":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
                cls._instance._register_builtins()
            return cls._instance

    # --- registration ---

    def register(
        self,
        name: str,
        description: str,
        loader: Callable[[], object],
        tags: Optional[List[str]] = None,
    ) -> None:
        """Register a skill. Safe to call multiple times; last wins."""
        self._entries[name] = SkillEntry(
            name=name, description=description, loader=loader, tags=tags or []
        )

    def _register_builtins(self) -> None:
        """Register the skills that ship with Foci.

        Each loader is a lambda over the per-skill `get_*_skill()` factory
        that each module already exposes — no new singletons are created.
        """
        if self._initialised_from_builtins:
            return
        self._initialised_from_builtins = True

        # Import lazily inside the loaders so merely touching the registry
        # doesn't force every skill module to import.
        def _file():
            from src.skills.file_skill import get_file_skill
            return get_file_skill()

        def _git():
            from src.skills.git_skill import git_commit  # module-level fn
            return git_commit

        def _db():
            from src.skills.db_skill import get_db_skill
            return get_db_skill()

        def _email():
            from src.skills.email_skill import get_email_skill
            return get_email_skill()

        def _web_search():
            from src.skills.web_search_skill import get_web_search_skill
            return get_web_search_skill()

        def _browser():
            from src.skills.browser_skill import get_browser_skill
            return get_browser_skill()

        def _github():
            from src.skills.github_skill import get_github_skill
            return get_github_skill()

        def _mcp():
            from src.skills.mcp_client import get_mcp_client
            return get_mcp_client()

        def _dep():
            from src.skills.dependency_skill import get_dependency_skill
            return get_dependency_skill()

        def _page():
            from src.skills.page_extractor import get_page_extractor
            return get_page_extractor()

        def _editing():
            from src.skills.editing_skill import get_editing_skill
            return get_editing_skill()

        def _telegram():
            from src.skills.telegram_skill import get_telegram_skill
            return get_telegram_skill()

        self.register("file_skill", "atomic file writes, JSON helpers, directory listing", _file, ["io"])
        self.register("git_skill", "commits, branches, focus-branch creation", _git, ["vcs"])
        self.register("db_skill", "SQLite facts, vector snapshots, research logging", _db, ["memory"])
        self.register("email_skill", "IMAP/SMTP email via configured provider", _email, ["comm"])
        self.register("web_search_skill", "per-engine health routing, rolling metrics", _web_search, ["research"])
        self.register("browser_skill", "navigation, clicks, form fills, screenshots", _browser, ["research"])
        self.register("github_skill", "issues + PRs from agent signals", _github, ["vcs"])
        self.register("mcp_client", "Model Context Protocol bridge (search, docs, browser, git, etc.)", _mcp, ["external"])
        self.register("dependency_skill", "package resolution + install verification", _dep, ["io"])
        self.register("page_extractor", "structured data extraction from HTML pages", _page, ["research"])
        self.register("editing_skill", "Read / Edit / Grep / Glob tool primitives for surgical code edits", _editing, ["io", "coding"])
        self.register("telegram_skill", "Telegram outbound send via Heimdall channel adapter", _telegram, ["comm"])

    # --- introspection ---

    def names(self) -> List[str]:
        return sorted(self._entries.keys())

    def get_entry(self, name: str) -> Optional[SkillEntry]:
        return self._entries.get(name)

    def index_text(self, tag: Optional[str] = None, verbose: bool = False) -> str:
        """Compact, promptable index of available skills.

        With `verbose=False` (default, the form used for deferred mode in
        agent prompts) returns a single line:
            AVAILABLE SKILLS: file_skill, git_skill, db_skill, ...
        — agents that need a full schema fetch it lazily via
        `schema_text([names])`.

        With `verbose=True` returns one `- name — description` line per
        skill, for use in developer-facing surfaces.
        """
        entries = [e for e in self._entries.values() if tag is None or tag in e.tags]
        entries.sort(key=lambda e: e.name)
        if not entries:
            return ""
        if not verbose:
            return "AVAILABLE SKILLS: " + ", ".join(e.name for e in entries) + \
                "\n  (call registry.schema_text([names]) for signatures)"
        lines = ["AVAILABLE SKILLS (name — description):"]
        for e in entries:
            lines.append(f"  - {e.name} — {e.description}")
        return "\n".join(lines)

    def schema_text(self, names: List[str]) -> str:
        """Render per-skill schemas for the named skills only.

        Loads each skill lazily (first use) and extracts the class-level
        docstring. This is the ToolSearch-style deferral: prompts carry
        only what the agent actually intends to call this turn.
        """
        if not names:
            return ""
        parts: List[str] = []
        for name in names:
            entry = self._entries.get(name)
            if entry is None:
                parts.append(f"# {name}: unknown skill")
                continue
            if entry._schema_cache is None:
                entry._schema_cache = self._build_schema(entry)
            parts.append(entry._schema_cache)
        return "\n\n".join(parts)

    @staticmethod
    def _build_schema(entry: SkillEntry) -> str:
        """Extract a compact schema from a loaded skill instance."""
        try:
            obj = entry.loader()
        except Exception as exc:  # noqa: BLE001
            return f"# {entry.name}: (unavailable: {exc.__class__.__name__})"
        doc = (getattr(obj, "__doc__", None) or "").strip()
        # Keep schema bounded — class docstring's first paragraph is plenty.
        if doc:
            doc = doc.split("\n\n", 1)[0].strip()
        cls = type(obj).__name__ if not callable(obj) or hasattr(obj, "__self__") else getattr(obj, "__name__", entry.name)
        header = f"## {entry.name} ({cls})"
        if doc:
            return f"{header}\n{doc}"
        return f"{header}\n(no docstring available)"

    # --- test hooks ---

    def _reset_for_tests(self) -> None:
        self._entries.clear()
        self._initialised_from_builtins = False


def get_skill_registry() -> SkillRegistry:
    return SkillRegistry.get()
