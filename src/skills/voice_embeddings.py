# src/skills/voice_embeddings.py
"""
Voice tuning-fork embeddings.

Tuning-fork samples live in `loki-site/VOICE_TUNING_FORKS.md` and are
intentionally not injected into prose-generation prompts — that's what
was causing writer drafts to reproduce them verbatim. Instead, this
module embeds each fork via the same Ollama mxbai-embed-large backend
ChromaDB already uses, and exposes a post-draft check that flags
plagiarism (similarity too high) or off-voice output (similarity too
low to the matching content-type fork).

Contract:

    VoiceEmbeddings(forks_path="loki-site/VOICE_TUNING_FORKS.md")
        .ensure_ingested()         # (re-)embed if mtime changed
        .check(draft_text,         # returns VoiceCheckResult
               content_type=None)

VoiceCheckResult fields:
    max_similarity: float       # max cosine sim to any fork
    top_match: dict             # {fork_id, content_type, title, sim}
    all_similarities: list[dict]
    plagiarism: bool            # max_similarity >= PLAGIARISM_BAND
    off_voice: bool             # same-content-type sim < OFF_VOICE_BAND

Collection lives in the existing ChromaDB directory under a dedicated
collection name (`voice_tuning_forks`). State cache at
`data/vector_memory/voice_tuning_forks.state.json` stores the source
file's mtime so we only re-embed when the file actually changed.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Dict, Optional, Any

# ─── tuning bands ─────────────────────────────────────────────────
# Similarities are cosine in [-1, 1]; with mxbai-embed-large on
# English prose, two random unrelated pieces of prose sit around
# 0.30–0.55, a near-verbatim paragraph sits above 0.90, and a
# paraphrase of the same subject sits around 0.65–0.80.
#
# We score two ways:
#   - whole-piece cosine (dilutes with length — mostly a sanity band)
#   - per-paragraph max cosine (catches single-paragraph plagiarism,
#     which is the failure mode we actually keep hitting)
#
# The effective trigger is the per-paragraph number.
PLAGIARISM_BAND = 0.88           # whole-piece; rarely the trigger
PARAGRAPH_PLAGIARISM_BAND = 0.78 # single-paragraph → force rewrite
OFF_VOICE_BAND = 0.40            # whole-piece < → soft warning (same ctype)

_COLLECTION_PREFIX = "voice_tuning_forks"
_STATE_PREFIX = "voice_tuning_forks"

# Legacy defaults, used when no voice name is supplied. Matches the
# pre-generalisation collection so existing embeddings aren't
# invalidated on upgrade.
_DEFAULT_VOICE_NAME = "loki"


@dataclass
class Fork:
    """One tuning-fork record."""
    fork_id: str             # stable id (e.g. "oped_quiet_revolution")
    content_type: str        # "op-ed" | "dispatch" | "showcase" | ...
    title: str               # section heading
    text: str                # the quoted passage


@dataclass
class VoiceCheckResult:
    max_similarity: float                            # whole-piece
    top_match: Optional[Dict[str, Any]]              # whole-piece top
    paragraph_max_similarity: float = 0.0            # best per-paragraph
    paragraph_top_match: Optional[Dict[str, Any]] = None
    all_similarities: List[Dict[str, Any]] = field(default_factory=list)
    plagiarism: bool = False
    off_voice: bool = False
    ingested: bool = True   # false if collection couldn't be built

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["plagiarism_band"] = PLAGIARISM_BAND
        d["paragraph_plagiarism_band"] = PARAGRAPH_PLAGIARISM_BAND
        d["off_voice_band"] = OFF_VOICE_BAND
        return d


def _parse_forks(markdown: str) -> List[Fork]:
    """Parse VOICE_TUNING_FORKS.md into discrete Fork records.

    Format we emit (keep in sync with the markdown file):

        ## <content_type_label> — *<title>*
        > line 1
        > line 2
        > …

    Content-type label is normalised: "Dispatch" → "dispatch",
    "Op-ed opening" → "op-ed", "Showcase blurb" → "showcase".
    """
    forks: List[Fork] = []
    # Match an H2 heading followed by one or more `>` blockquote lines.
    # DOTALL is fine because we stop on the next H2 boundary.
    pattern = re.compile(
        r"^##\s+([^\n]+?)\s+—\s+\*([^*]+)\*[^\n]*\n"      # heading
        r"(?:[ \t]*\n)*"                                   # blank line(s)
        r"((?:>[^\n]*\n?)+)",                              # blockquote
        re.MULTILINE,
    )
    for m in pattern.finditer(markdown):
        raw_type = m.group(1).strip().lower()
        title = m.group(2).strip()
        body = m.group(3)
        # Strip leading "> " from each line.
        text = "\n".join(
            ln.lstrip(">").strip()
            for ln in body.splitlines() if ln.strip()
        ).strip()
        # Normalise content_type label.
        ctype = raw_type
        if "op-ed" in ctype or "op ed" in ctype:
            ctype = "op-ed"
        elif "dispatch" in ctype:
            ctype = "dispatch"
        elif "showcase" in ctype:
            ctype = "showcase"
        elif "editorial" in ctype:
            ctype = "editorial"
        # Stable id from title.
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
        fork_id = f"{ctype}_{slug}"
        forks.append(Fork(
            fork_id=fork_id,
            content_type=ctype,
            title=title,
            text=text,
        ))
    return forks


class VoiceEmbeddings:
    """Per-voice ChromaDB collection for tuning forks. Thread-safe.

    Each voice keeps its own `voice_tuning_forks_<name>` collection
    and state file so two voices don't clobber each other.

    Acquire via `.instance(voice_name, forks_path)`. The same voice
    name always returns the same instance (cached). A mismatched
    forks_path triggers re-initialisation.
    """

    # Cache keyed by voice name so each voice has one live instance.
    _instances: Dict[str, "VoiceEmbeddings"] = {}
    _instance_lock = threading.Lock()

    @classmethod
    def instance(cls, voice_name: Optional[str] = None,
                 forks_path: Optional[str] = None) -> "VoiceEmbeddings":
        vname = (voice_name or _DEFAULT_VOICE_NAME).strip()
        with cls._instance_lock:
            existing = cls._instances.get(vname)
            if existing is not None and (
                    not forks_path
                    or forks_path == existing.forks_path):
                return existing
            inst = cls(voice_name=vname, forks_path=forks_path)
            cls._instances[vname] = inst
            return inst

    def __init__(self, voice_name: Optional[str] = None,
                 forks_path: Optional[str] = None):
        self.voice_name = (voice_name or _DEFAULT_VOICE_NAME).strip()
        # Fallback forks path for the legacy default voice. Other
        # voices MUST pass their own path — or the voice config
        # (which is the usual caller) resolves it upstream.
        if forks_path is None and self.voice_name == _DEFAULT_VOICE_NAME:
            forks_path = str(
                Path("loki-site") / "VOICE_TUNING_FORKS.md")
        self.forks_path = str(forks_path) if forks_path else ""
        self._collection_name = f"{_COLLECTION_PREFIX}_{self.voice_name}"
        self._state_filename = (
            f"{_STATE_PREFIX}_{self.voice_name}.state.json")
        self._ingested_mtime: Optional[float] = None
        self._memory = None            # lazy: VectorMemory
        self._collection = None        # lazy: chromadb collection
        self._state_path: Optional[Path] = None
        self._forks: List[Fork] = []
        self._init_lock = threading.Lock()

    # ─── lazy init ────────────────────────────────────────────────
    def _ensure_backend(self) -> bool:
        """Initialise the underlying VectorMemory and load cached state.
        Returns True on success, False if the embedding backend isn't
        available (e.g. Ollama not running). Callers that get False
        should skip the voice check gracefully.
        """
        if self._collection is not None:
            return True
        try:
            from src.memory.vector_memory import VectorMemory
            from src.config.slate import slate_data_dir
            self._memory = VectorMemory(
                collection_name=self._collection_name)
            self._collection = self._memory.collection
            self._state_path = (
                slate_data_dir() / "vector_memory"
                / self._state_filename
            )
            if self._state_path.exists():
                try:
                    st = json.loads(self._state_path.read_text("utf-8"))
                    self._ingested_mtime = st.get("mtime")
                except Exception:
                    self._ingested_mtime = None
            return True
        except Exception as exc:
            print(
                f"⚠️ [voice_embeddings] backend init failed ({exc}); "
                f"voice check will no-op"
            )
            return False

    # ─── ingest ───────────────────────────────────────────────────
    def ensure_ingested(self) -> bool:
        """Re-embed the tuning forks if the source file has changed.
        Idempotent; safe to call on every draft.
        """
        if not self._ensure_backend():
            return False
        with self._init_lock:
            p = Path(self.forks_path)
            if not p.exists():
                print(
                    f"⚠️ [voice_embeddings] forks file not found: "
                    f"{self.forks_path}"
                )
                return False
            mtime = p.stat().st_mtime
            if (self._ingested_mtime == mtime
                    and self._collection.count() > 0
                    and self._forks):
                return True   # already up-to-date in this process

            text = p.read_text(encoding="utf-8")
            forks = _parse_forks(text)
            if not forks:
                print(
                    "⚠️ [voice_embeddings] parsed 0 forks from "
                    f"{self.forks_path} — ingestion skipped"
                )
                return False

            # Clear the existing collection and re-ingest. Using
            # deterministic ids means a second run would upsert, but
            # clearing is simpler and runs rarely (only on mtime change).
            try:
                existing_ids = self._collection.get().get("ids", [])
                if existing_ids:
                    self._collection.delete(ids=existing_ids)
            except Exception as exc:
                print(
                    f"⚠️ [voice_embeddings] failed to clear collection "
                    f"({exc}); will attempt overwrite"
                )

            try:
                self._collection.add(
                    ids=[f.fork_id for f in forks],
                    documents=[f.text for f in forks],
                    metadatas=[
                        {
                            "content_type": f.content_type,
                            "title": f.title,
                            "fork_id": f.fork_id,
                        }
                        for f in forks
                    ],
                )
            except Exception as exc:
                print(f"⚠️ [voice_embeddings] add failed: {exc}")
                return False

            self._forks = forks
            self._ingested_mtime = mtime
            # Persist mtime for next process
            try:
                if self._state_path is not None:
                    self._state_path.parent.mkdir(
                        parents=True, exist_ok=True
                    )
                    self._state_path.write_text(
                        json.dumps({"mtime": mtime,
                                    "fork_ids": [f.fork_id for f in forks]}),
                        encoding="utf-8",
                    )
            except Exception:
                pass

            print(
                f"✨ [voice_embeddings] ingested {len(forks)} fork(s) "
                f"from {self.forks_path} "
                f"(content_types: "
                f"{sorted({f.content_type for f in forks})})"
            )
            return True

    # ─── check ────────────────────────────────────────────────────
    def check(
        self,
        draft: str,
        content_type: Optional[str] = None,
    ) -> VoiceCheckResult:
        """Score a draft against all tuning forks.

        Returns an empty-ish result with ingested=False if the
        backend couldn't initialise, so callers can degrade to
        no-op instead of raising.
        """
        if not draft or not draft.strip():
            return VoiceCheckResult(
                max_similarity=0.0, top_match=None, ingested=True
            )
        ok = self.ensure_ingested()
        if not ok:
            return VoiceCheckResult(
                max_similarity=0.0, top_match=None, ingested=False
            )

        # Query top-N ≈ number of forks so we get a full similarity
        # picture. Cosine distance → similarity = 1 - distance.
        n = max(len(self._forks), 1)
        try:
            results = self._collection.query(
                query_texts=[draft],
                n_results=n,
                include=["metadatas", "distances"],
            )
        except Exception as exc:
            print(f"⚠️ [voice_embeddings] query failed: {exc}")
            return VoiceCheckResult(
                max_similarity=0.0, top_match=None, ingested=False
            )

        sims: List[Dict[str, Any]] = []
        ids = (results.get("ids") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        for fid, meta, dist in zip(ids, metas, dists):
            sim = 1.0 - float(dist)
            sims.append({
                "fork_id": fid,
                "content_type": (meta or {}).get("content_type", ""),
                "title": (meta or {}).get("title", ""),
                "similarity": sim,
            })

        if not sims:
            return VoiceCheckResult(
                max_similarity=0.0, top_match=None, ingested=True
            )

        sims.sort(key=lambda s: s["similarity"], reverse=True)
        top = sims[0]
        max_sim = top["similarity"]

        # Per-paragraph pass — catches single-paragraph plagiarism that
        # whole-piece similarity dilutes. Skip the byline (2nd line) and
        # the title (1st line) by ignoring very short paragraphs.
        para_max = 0.0
        para_top: Optional[Dict[str, Any]] = None
        try:
            paragraphs = self._extract_paragraphs(draft)
            for para in paragraphs:
                if len(para) < 80:      # skip titles, bylines, etc.
                    continue
                res = self._collection.query(
                    query_texts=[para],
                    n_results=1,
                    include=["metadatas", "distances"],
                )
                pids = (res.get("ids") or [[]])[0]
                pmetas = (res.get("metadatas") or [[]])[0]
                pdists = (res.get("distances") or [[]])[0]
                if not pdists:
                    continue
                psim = 1.0 - float(pdists[0])
                if psim > para_max:
                    para_max = psim
                    para_top = {
                        "fork_id": pids[0] if pids else "",
                        "content_type":
                            (pmetas[0] if pmetas else {}).get(
                                "content_type", ""),
                        "title":
                            (pmetas[0] if pmetas else {}).get(
                                "title", ""),
                        "similarity": psim,
                        "paragraph_preview": para[:120],
                    }
        except Exception as exc:
            print(
                f"⚠️ [voice_embeddings] per-paragraph scan failed "
                f"({exc}); falling back to whole-piece score"
            )

        plagiarism = (
            max_sim >= PLAGIARISM_BAND
            or para_max >= PARAGRAPH_PLAGIARISM_BAND
        )
        off_voice = False
        if content_type:
            same_type = [
                s for s in sims
                if s.get("content_type") == content_type
            ]
            if same_type:
                best_same = max(s["similarity"] for s in same_type)
                off_voice = best_same < OFF_VOICE_BAND

        return VoiceCheckResult(
            max_similarity=max_sim,
            top_match=top,
            paragraph_max_similarity=para_max,
            paragraph_top_match=para_top,
            all_similarities=sims,
            plagiarism=plagiarism,
            off_voice=off_voice,
            ingested=True,
        )

    @staticmethod
    def _extract_paragraphs(text: str) -> List[str]:
        """Split markdown/plain draft into body paragraphs for
        per-paragraph scoring. Strips blockquote markers and collapses
        single newlines inside a paragraph.
        """
        chunks: List[str] = []
        buf: List[str] = []
        for ln in text.splitlines():
            if not ln.strip():
                if buf:
                    chunks.append(" ".join(buf).strip())
                    buf = []
                continue
            s = ln.lstrip("> ").strip()
            if not s:
                continue
            # Skip pure-heading lines — they aren't prose.
            if s.startswith("#"):
                continue
            buf.append(s)
        if buf:
            chunks.append(" ".join(buf).strip())
        return [c for c in chunks if c]
