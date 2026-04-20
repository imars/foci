# src/memory/simple_memory.py
"""SimpleMemory — Foci persistent memory (now with auto-prune + slate support)
ALL file I/O (mkdir, read, write, JSON, migration) goes through src.skills.file_skill.py.
Slate support: paths derived from src.config.slate at init time.
"""
import threading
from pathlib import Path
from typing import Any, Optional
from src.skills.file_skill import get_file_skill


class SimpleMemory:
    _instance: Optional["SimpleMemory"] = None

    def __new__(cls, path: str | None = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, path: str | None = None):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self._lock = threading.Lock()
        from src.config.slate import slate_data_dir
        data_dir = slate_data_dir()
        self._data_dir = str(data_dir)
        self._filename = "memory.json"
        self.path = data_dir / self._filename
        self.file_skill = get_file_skill()
        self._migrate_if_needed()

        if not self.file_skill.read_json(self._filename, self._data_dir):
            self.file_skill.write_json(self._filename, {}, self._data_dir)
        print(f"✅ SimpleMemory singleton initialized at {self.path}")

    def _migrate_if_needed(self):
        data = self.file_skill.read_json(self._filename, self._data_dir)
        if isinstance(data, list):
            print(f"🔄 [SimpleMemory] Migrating legacy list → KV structure")
            new_data = {
                "messages": data,
                "llm_stats": {"calls": 0, "model": "gpt-3.5-turbo", "total_tokens": 0}
            }
            self.file_skill.write_json(self._filename, new_data, self._data_dir)
            print(f"✅ Migration complete — {len(data)} messages moved")

    def set(self, key: str, data: Any):
        with self._lock:
            try:
                mem = self.file_skill.read_json(self._filename, self._data_dir)
                mem[str(key)] = data
                self.file_skill.write_json(self._filename, mem, self._data_dir)

                if key == "messages":
                    print(f"💾 [SimpleMemory] Saved {len(data)} messages to memory.json")
                elif key == "llm_stats":
                    print(f"💾 [SimpleMemory] Saved LLM stats: {data.get('calls', 0)} calls")
            except Exception as e:
                print(f"❌ [SimpleMemory] Save failed for {key}: {e}")
                self.file_skill.write_json(self._filename, {str(key): data}, self._data_dir)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            try:
                mem = self.file_skill.read_json(self._filename, self._data_dir)
                value = mem.get(str(key), default)
                if key == "messages" and isinstance(value, list):
                    print(f"📖 [SimpleMemory] Loaded {len(value)} messages")
                elif key == "llm_stats":
                    print(f"📖 [SimpleMemory] Loaded LLM stats: {value.get('calls', 0)} calls")
                return value
            except Exception:
                return default

    def add_message(self, message: Any):
        try:
            messages = self.get("messages", [])
            if not isinstance(messages, list):
                messages = []
            if hasattr(message, "content"):
                msg_dict = {
                    "type": type(message).__name__.replace("Message", "").lower(),
                    "content": getattr(message, "content", str(message)),
                    "additional_kwargs": getattr(message, "additional_kwargs", {}),
                }
            else:
                msg_dict = message if isinstance(message, dict) else {"content": str(message), "type": "unknown"}
            messages.append(msg_dict)
            self.set("messages", messages)
            print(f"💾 [SimpleMemory] Added 1 message (total now: {len(messages)})")
            # focus_015 inc.5: every-N trigger. Fires maybe_compact() off
            # the main thread so the add_message caller never blocks on
            # an LLM summarise call. Strictly best-effort — any failure
            # is logged and the message is already persisted above.
            self._maybe_trigger_every_n(len(messages))
        except Exception as e:
            print(f"❌ [SimpleMemory] add_message failed: {e}")

    def _maybe_trigger_every_n(self, total_msg_count: int) -> None:
        """Fire compaction on every-N crossings when configured."""
        cfg = self._compaction_config()
        if not cfg.get("enabled"):
            return
        n = int(cfg.get("every_n_messages") or 0)
        if n <= 0:
            return
        if total_msg_count % n != 0:
            return
        import threading as _t
        _t.Thread(
            target=self.maybe_compact, daemon=True,
            name="simple-memory-compact-every-n",
        ).start()

    def trigger_on_session_stop(self) -> None:
        """focus_015 inc.5: fire compaction on session-close when configured.

        Session store / runtime_wrapper call this when a session is closed
        or cancelled. Runs on a background thread so the caller never
        blocks on an LLM summariser.
        """
        cfg = self._compaction_config()
        if not cfg.get("enabled") or not cfg.get("on_session_stop"):
            return
        import threading as _t
        _t.Thread(
            target=self.maybe_compact, daemon=True,
            name="simple-memory-compact-on-stop",
        ).start()

    def prune_duplicates(self):
        """Remove exact duplicate messages (keep newest copy). Called automatically after every research run."""
        try:
            messages = self.get("messages", [])
            if not messages:
                return
            original_count = len(messages)
            unique = []
            seen = set()
            for m in reversed(messages):
                key = str(m.get("content", m))[:300]  # fuzzy-safe key
                if key not in seen:
                    seen.add(key)
                    unique.append(m)
            cleaned = list(reversed(unique))
            self.set("messages", cleaned)
            new_count = len(cleaned)
            if new_count < original_count:
                print(f"🧹 [SimpleMemory] Auto-pruned {original_count - new_count} duplicates → {new_count} messages kept")
            return new_count
        except Exception as e:
            print(f"⚠️ Auto-prune failed: {e}")
            return None

    # --- Semantic compaction (focus_012 increment 2) ---
    # Replace the dedup-only auto-prune with an LLM-written rolling summary
    # of older messages, so a long session retains key context instead of
    # losing it. Opt-in behind a flag; a failing summariser degrades to a
    # no-op (never to message loss).

    ROLLING_SUMMARY_KEY = "rolling_summary"
    COMPACTION_DEFAULTS = {
        "enabled": False,       # default off — keep historical behaviour
        "threshold_n": 50,      # compact once messages exceeds this count
        "keep_recent_n": 20,    # always keep this many most-recent verbatim
        "min_summarise_n": 10,  # don't bother if fewer than this get summarised
        # focus_015 inc.5 triggers — all default off / silent so flipping
        # `enabled` alone doesn't suddenly start firing compactions.
        "on_session_stop": False,    # fire maybe_compact() on session close
        "every_n_messages": 0,       # fire every N add_message() calls; 0 disables
    }

    def _compaction_config(self) -> dict:
        """Resolve compaction settings from config.yaml, falling back to defaults."""
        cfg = dict(self.COMPACTION_DEFAULTS)
        try:
            import yaml
            from pathlib import Path
            path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"
            if path.exists():
                data = yaml.safe_load(path.read_text()) or {}
                section = ((data.get("memory") or {}).get("compaction") or {})
                for k, v in section.items():
                    if k in cfg:
                        cfg[k] = v
        except Exception:  # noqa: BLE001 — config read failure must never break memory
            pass
        return cfg

    @staticmethod
    def _default_summariser(messages: list) -> str:
        """Fallback summariser used when no explicit one is passed.

        Uses the project's LLM pool via lazy import. Bounded output size.
        If the LLM call fails for any reason, returns an empty string so
        the caller degrades to a no-op instead of losing messages.
        """
        try:
            from src.runtime.llm_provider import LLMProvider
            provider = LLMProvider()
            # Keep the prompt bounded — collapsed bullets, no JSON overhead.
            joined = "\n".join(
                f"- [{m.get('type','msg')}] {str(m.get('content',''))[:500]}"
                for m in messages[-200:]
            )
            prompt = (
                "Compact these conversation messages into a dense rolling "
                "summary (≤400 words). Preserve: decisions made, open "
                "questions, user preferences, and any named files or "
                "people. Drop pleasantries, redundant acknowledgements, "
                "and verbatim agent boilerplate.\n\n"
                f"MESSAGES:\n{joined}\n\nROLLING SUMMARY:"
            )
            from src.observation import call_context
            with call_context(caller="rolling_summary"):
                resp = provider.llm.invoke(prompt)
            text = getattr(resp, "content", None) or str(resp)
            return (text or "").strip()[:4000]
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ [SimpleMemory] default summariser failed: {exc}")
            return ""

    def compact_messages(
        self,
        summarise_fn=None,
        *,
        threshold_n: Optional[int] = None,
        keep_recent_n: Optional[int] = None,
        min_summarise_n: Optional[int] = None,
    ) -> dict:
        """Fold older messages into a rolling summary.

        Returns a status dict: `{summarised, kept, skipped, reason}`. Safe
        to call concurrently — the lock serialises read→write. If the
        summariser returns an empty string the operation is skipped and
        no messages are lost.

        Args:
          summarise_fn: callable(list[dict]) -> str. Defaults to the
            LLM-backed summariser; pass a stub in tests.
        """
        cfg = self._compaction_config()
        th = threshold_n if threshold_n is not None else cfg["threshold_n"]
        keep = keep_recent_n if keep_recent_n is not None else cfg["keep_recent_n"]
        floor = min_summarise_n if min_summarise_n is not None else cfg["min_summarise_n"]
        fn = summarise_fn or self._default_summariser

        with self._lock:
            try:
                mem = self.file_skill.read_json(self._filename, self._data_dir) or {}
            except Exception:
                mem = {}

            messages = mem.get("messages", []) or []
            if len(messages) < th:
                return {"summarised": 0, "kept": len(messages), "skipped": True,
                        "reason": f"below threshold ({len(messages)} < {th})"}
            if keep <= 0:
                older, recent = list(messages), []
            else:
                older = messages[:-keep]
                recent = messages[-keep:]
            if len(older) < floor:
                return {"summarised": 0, "kept": len(messages), "skipped": True,
                        "reason": f"too few to summarise ({len(older)} < {floor})"}

        # Summarise outside the lock — LLM calls can take seconds.
        summary = fn(older) or ""
        if not summary.strip():
            return {"summarised": 0, "kept": len(messages), "skipped": True,
                    "reason": "summariser returned empty (degrade to no-op)"}

        with self._lock:
            # Re-read under lock in case messages grew during the LLM call.
            try:
                mem = self.file_skill.read_json(self._filename, self._data_dir) or {}
            except Exception:
                mem = {}
            messages = mem.get("messages", []) or []
            # Keep whatever has arrived since we started + the recent slice
            # we intended to preserve. Worst case we re-summarise next call.
            tail = messages[-keep:] if keep > 0 else []
            prior_summary = mem.get(self.ROLLING_SUMMARY_KEY, "") or ""
            combined = (
                (prior_summary + "\n\n--- NEW COMPACTION ---\n\n" + summary).strip()
                if prior_summary else summary
            )
            mem[self.ROLLING_SUMMARY_KEY] = combined[-8000:]
            mem["messages"] = tail
            self.file_skill.write_json(self._filename, mem, self._data_dir)

        summarised_count = len(older)
        print(
            f"🗜️  [SimpleMemory] Compacted {summarised_count} older message(s) → "
            f"{len(combined)}-char rolling summary; kept {len(tail)} recent."
        )
        return {"summarised": summarised_count, "kept": len(tail), "skipped": False,
                "reason": "ok"}

    def maybe_compact(self, summarise_fn=None) -> dict:
        """Compact only when the config flag is enabled. Safe no-op otherwise."""
        cfg = self._compaction_config()
        if not cfg.get("enabled", False):
            return {"summarised": 0, "kept": 0, "skipped": True,
                    "reason": "compaction disabled in config"}
        return self.compact_messages(summarise_fn=summarise_fn)

    def get_rolling_summary(self) -> str:
        return self.get(self.ROLLING_SUMMARY_KEY, "") or ""

    store = set
    retrieve = get


# Lazy singleton factory (matches VectorMemory/DbSkill pattern)
_memory_instance: Optional["SimpleMemory"] = None


def get_memory() -> SimpleMemory:
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = SimpleMemory()
    return _memory_instance


# PEP 562 module-level __getattr__ for backward compatibility:
# `from src.memory.simple_memory import memory` resolves lazily.
def __getattr__(name):
    if name == "memory":
        return get_memory()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
