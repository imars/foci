# src/voices/voice.py
"""Voice data model + on-disk registry.

Each voice lives in `voices/<name>/voice.yaml`. The yaml is a thin
pointer file — it does NOT duplicate identity/style content, it
references wherever those live in the repo. This lets a voice reuse
existing assistant YAMLs (Loki) or package everything in its own
directory (a user's new voice).

A voice.yaml looks like:

    name: loki
    display_name: Loki
    description: >
      Norse trickster archetype. Dry, specific, deadpan, mythic in one
      sharp image.

    identity_files:
      - src/agents/assistant/Loki.yaml
      - src/agents/assistant/önd.yaml
    style_guide_path: loki-site/VOICE.md
    tuning_forks_path: loki-site/VOICE_TUNING_FORKS.md

    byline_template: "By {display_name} · {date}"
    bylined_types: [op-ed, editorial, dispatch]
    factual_types: [op-ed, editorial, dispatch]

    burned_phrases:
      - The giants stomp around
      - hands too small and too many
    burned_topics:
      - the quiet revolution of small minds

    model_hint: null   # optional provider/model preference

Paths can be absolute, relative to the voice.yaml's own directory, or
relative to the repo root — they're resolved in that order.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

DEFAULT_VOICES_DIR = "voices"
DEFAULT_VOICE = "loki"


@dataclass
class Voice:
    """Loaded voice config. Immutable after construction.

    Most fields map 1:1 to voice.yaml keys. `source_path` and
    `source_mtime` let callers detect when a voice file changed on
    disk (e.g. the embedding cache).
    """

    name: str
    display_name: str
    description: str = ""
    identity_files: Tuple[str, ...] = ()
    style_guide_path: Optional[str] = None
    tuning_forks_path: Optional[str] = None
    burned_phrases: Tuple[str, ...] = ()
    burned_topics: Tuple[str, ...] = ()
    byline_template: str = "By {display_name} · {date}"
    bylined_types: Tuple[str, ...] = ("op-ed", "editorial", "dispatch")
    factual_types: Tuple[str, ...] = ("op-ed", "editorial", "dispatch")
    model_hint: Optional[str] = None
    # For provenance / reload-on-change:
    source_path: Optional[str] = None
    source_mtime: Optional[float] = None

    # ── convenience ──────────────────────────────────────────────
    def byline(self, today_iso: str) -> str:
        try:
            return self.byline_template.format(
                display_name=self.display_name, date=today_iso)
        except (IndexError, KeyError) as exc:
            # Misformatted template — fall back to a safe default so
            # drafting doesn't crash.
            print(
                f"⚠️ [voice:{self.name}] byline_template "
                f"{self.byline_template!r} malformed ({exc}); falling "
                "back to default"
            )
            return f"By {self.display_name} · {today_iso}"

    def is_bylined(self, content_type: str) -> bool:
        return content_type in self.bylined_types

    def is_factual(self, content_type: str) -> bool:
        return content_type in self.factual_types

    def as_display_dict(self) -> Dict[str, Any]:
        """Compact view for logs / CLI listings."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "identity_files": list(self.identity_files),
            "style_guide_path": self.style_guide_path,
            "tuning_forks_path": self.tuning_forks_path,
            "n_burned_phrases": len(self.burned_phrases),
            "n_burned_topics": len(self.burned_topics),
        }

    # ── factory ──────────────────────────────────────────────────
    @classmethod
    def from_yaml(cls, path: str) -> "Voice":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"voice yaml not found: {path}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(
                f"voice yaml must be a mapping: {path}"
            )
        base_dir = p.parent.resolve()
        repo_root = Path.cwd()

        def _resolve(s: Optional[str]) -> Optional[str]:
            if not s:
                return None
            sp = Path(s)
            if sp.is_absolute():
                return str(sp)
            near = base_dir / sp
            if near.exists():
                return str(near.resolve())
            root = repo_root / sp
            if root.exists():
                return str(root.resolve())
            # Preserve the original string so the caller can surface a
            # useful "file missing" error downstream.
            return str(near)

        identity_files = tuple(
            r for r in (_resolve(f)
                        for f in (data.get("identity_files") or []))
            if r
        )
        style_guide_path = _resolve(data.get("style_guide_path"))
        tuning_forks_path = _resolve(data.get("tuning_forks_path"))

        return cls(
            name=str(data.get("name", p.parent.name)),
            display_name=str(
                data.get("display_name", p.parent.name.capitalize())),
            description=str(data.get("description", "")).strip(),
            identity_files=identity_files,
            style_guide_path=style_guide_path,
            tuning_forks_path=tuning_forks_path,
            burned_phrases=tuple(
                str(x) for x in (data.get("burned_phrases") or [])),
            burned_topics=tuple(
                str(x) for x in (data.get("burned_topics") or [])),
            byline_template=str(
                data.get("byline_template",
                         "By {display_name} · {date}")
            ),
            bylined_types=tuple(
                str(x) for x in (data.get("bylined_types") or
                                 ("op-ed", "editorial", "dispatch"))),
            factual_types=tuple(
                str(x) for x in (data.get("factual_types") or
                                 ("op-ed", "editorial", "dispatch"))),
            model_hint=(
                str(data["model_hint"])
                if data.get("model_hint") is not None else None
            ),
            source_path=str(p.resolve()),
            source_mtime=p.stat().st_mtime,
        )


class VoiceRegistry:
    """On-disk registry. Caches by (voices_dir, name). Reloads when the
    voice.yaml mtime changes, so authoring a voice is a hot-edit loop.

    Thread-safe.
    """

    _lock = threading.Lock()
    _cache: Dict[str, Voice] = {}

    @classmethod
    def load(cls, name: str = DEFAULT_VOICE,
             voices_dir: str = DEFAULT_VOICES_DIR) -> Voice:
        key = f"{voices_dir}:{name}"
        yaml_path = Path(voices_dir) / name / "voice.yaml"
        with cls._lock:
            cached = cls._cache.get(key)
            if cached is not None and cached.source_path:
                try:
                    current_mtime = Path(
                        cached.source_path).stat().st_mtime
                    if cached.source_mtime == current_mtime:
                        return cached
                except OSError:
                    # File moved/deleted — fall through to reload.
                    pass
            if not yaml_path.exists():
                raise FileNotFoundError(
                    f"voice '{name}' not found at {yaml_path} "
                    f"(available: {cls.list_available(voices_dir)})"
                )
            voice = Voice.from_yaml(str(yaml_path))
            cls._cache[key] = voice
            return voice

    @classmethod
    def list_available(
            cls, voices_dir: str = DEFAULT_VOICES_DIR) -> List[str]:
        d = Path(voices_dir)
        if not d.exists():
            return []
        return sorted(
            p.name for p in d.iterdir()
            if p.is_dir()
            and (p / "voice.yaml").exists()
            and not p.name.startswith(".")
            and not p.name.startswith("_")
        )

    @classmethod
    def invalidate(cls, name: Optional[str] = None,
                   voices_dir: str = DEFAULT_VOICES_DIR) -> None:
        with cls._lock:
            if name is None:
                cls._cache.clear()
            else:
                cls._cache.pop(f"{voices_dir}:{name}", None)


def resolve_voice(voice: Any,
                  voices_dir: str = DEFAULT_VOICES_DIR) -> Voice:
    """Accept a Voice, a string name, or None → returns a Voice.

    Used in entry points (WriterRequest, CLI, adapter) to normalise
    whatever the caller passed.
    """
    if isinstance(voice, Voice):
        return voice
    if voice is None or voice == "":
        return VoiceRegistry.load(DEFAULT_VOICE, voices_dir)
    return VoiceRegistry.load(str(voice), voices_dir)
