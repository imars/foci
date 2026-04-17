"""Voice registry and model for Foci's writer pipeline.

A *voice* is a loadable, persistent description of a writing persona —
identity, style guide, tuning forks, byline, burned phrases. The writer
pipeline embodies a voice rather than hard-coding one.

Default voice is `loki` (Foci's in-house trickster). Additional voices
are created by dropping a directory under `voices/<name>/` with a
`voice.yaml` pointing at that voice's identity files, style guide, and
tuning forks.

    from src.voices import Voice, VoiceRegistry, DEFAULT_VOICE
    loki = VoiceRegistry.load("loki")
    names = VoiceRegistry.list_available()
"""
from .voice import (
    Voice,
    VoiceRegistry,
    resolve_voice,
    DEFAULT_VOICE,
    DEFAULT_VOICES_DIR,
)

__all__ = [
    "Voice",
    "VoiceRegistry",
    "resolve_voice",
    "DEFAULT_VOICE",
    "DEFAULT_VOICES_DIR",
]
