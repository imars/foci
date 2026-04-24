# src/agents/writer_pipeline.py
"""
Writer pipeline — standalone prose generation for Loki's voice.

Three usage modes:

    # 1) Standalone / singleton
    from src.agents.writer_pipeline import WriterService, WriterRequest
    svc = WriterService.instance()
    result = svc.draft(WriterRequest(
        task="draft a dispatch about the new solver",
        content_type="dispatch",
        target_file="/tmp/out.md",
    ))
    print(result.text)

    # 2) Ensemble (N parallel candidates, best wins on voice+facts+length)
    result = svc.draft(WriterRequest(
        task="write an op-ed on X",
        content_type="op-ed",
        n_candidates=3,
    ))
    # result.candidates is [CandidateResult, ...]
    # result.chosen_index is the winner

    # 3) Pipeline-embedded (RuntimeWrapper uses this as an adapter)

The pipeline:

    1. Research brief (subject + queries → WebSearchSkill) for factual
       content types (op-ed, dispatch, editorial). Skippable.
    2. Draft turn.
    3. Retry-on-truncation on every LLM call.
    4. Self-check turn (hard-rejects: CTAs, anaphora, aphorisms,
       confected anecdotes, tuning-fork reuse).
    5. Plagiarism rewrite (only if embedding check flags paragraph-level
       plagiarism).
    6. Fact-rewrite (only if fact-coverage < threshold). Preserves voice.
    7. Voice-polish turn (always). Sharpens metaphor, cuts flatness,
       preserves every [n] citation, every named specific, length.

No off-voice rewrite step — it was destroying facts. The voice-polish
step is always-on and cheaper.
"""

from __future__ import annotations

import concurrent.futures as _cf
import json as _json
import re as _re
import threading
from dataclasses import dataclass, field, asdict, replace
from datetime import date as _date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ─── constants ────────────────────────────────────────────────────────
DEFAULT_AGENT_NAME = "writer"
DEFAULT_AGENT_DIR = "config/agents"

# Voice-specific constants (identity paths, burned phrases, etc.) are
# now loaded from the Voice config at request time — see
# src/voices/voice.py. The writer pipeline is voice-agnostic.

# Fact-check threshold: below this coverage, force a fact-rewrite.
FACT_COVERAGE_THRESHOLD = 0.40
FACT_MIN_CANDIDATES = 4  # need this many extracted specifics to judge

# Tighter threshold used when grounding comes from an inward corpus
# (git + design docs). Matches PublisherAgent's inward policy: the
# corpus is curated internal sources and an untraceable claim is more
# likely invention than editorial observation.
INWARD_FACT_COVERAGE_THRESHOLD = 0.70

# Floor for auto-gathered inward corpora. Falls back to web research
# when fewer entries are found — one stray commit in the window is
# not enough to anchor a dispatch.
AUTO_INWARD_MIN_SOURCES = 1


# ─── data models ──────────────────────────────────────────────────────
@dataclass
class WriterRequest:
    task: str
    content_type: str = "generic"
    # Voice: a voice name (resolved via VoiceRegistry) OR a Voice
    # instance. Defaults to the in-house loki voice for backwards
    # compatibility.
    voice: Any = None
    target_file: Optional[str] = None
    # If provided, overrides the voice's style_guide_path. Rare — most
    # callers let the voice decide.
    style_guide_path: Optional[str] = None
    context_files: List[str] = field(default_factory=list)
    output_format: str = "markdown"
    length_hint: str = ""
    draft_mode: bool = False
    # If provided, overrides the voice's byline template for this call.
    byline: Optional[str] = None
    research_enabled: Optional[bool] = None  # None = voice default
    # Pre-seeded grounding sources for inward / non-web pieces. Each
    # dict matches the shape that _research_brief builds: title, url,
    # snippet, optional date, optional query. When present AND
    # non-empty, the writer skips the web-research step and uses these
    # as both the Sources block in the draft prompt AND the haystack
    # for the fact-check / forced-rewrite. Empty list or None = no
    # pre-seeded corpus; behaviour falls back to the research_enabled
    # flag.
    context_sources: Optional[List[Dict[str, Any]]] = None
    # Explicit subject/angle pair used alongside context_sources to
    # render the "Chosen subject / Intended angle" header in the
    # sources block. Ignored when sources come from web research.
    context_subject: str = ""
    context_angle: str = ""
    # Per-request override of FACT_COVERAGE_THRESHOLD. Inward pieces
    # pass a tighter value (e.g. 0.70) because the grounding corpus
    # is a curated internal set and a claim that doesn't trace to it
    # is more likely an invention than an editorial observation.
    fact_coverage_threshold: Optional[float] = None
    n_candidates: int = 1                    # ensemble size
    # When calling inside a pipeline, the caller may already have
    # pooled an LLM — pass it in to skip provider init on this call.
    llm_override: Any = None

    def resolved_voice(self):
        """Resolve `self.voice` to a Voice instance."""
        from src.voices import resolve_voice
        return resolve_voice(self.voice)

    def resolved_research_enabled(self, voice) -> bool:
        if self.research_enabled is not None:
            return self.research_enabled
        return voice.is_factual(self.content_type)

    def resolved_byline(self, voice, today_iso: str) -> str:
        if self.byline:
            return self.byline
        if voice.is_bylined(self.content_type):
            return voice.byline(today_iso)
        return ""

    def resolved_style_guide(self, voice) -> Optional[str]:
        return self.style_guide_path or voice.style_guide_path


@dataclass
class VoiceScore:
    whole: float
    paragraph_max: float
    plagiarism: bool
    off_voice: bool
    top_match_title: str = ""
    top_match_fork_id: str = ""


@dataclass
class CandidateResult:
    text: str
    score: float
    voice: Optional[VoiceScore]
    fact_coverage: float
    truncated: bool
    word_count: int
    notes: List[str] = field(default_factory=list)


@dataclass
class WriterResult:
    text: str
    voice: Optional[VoiceScore]
    fact_coverage: float
    sources: List[Dict[str, Any]]
    subject: str = ""
    angle: str = ""
    candidates: List[CandidateResult] = field(default_factory=list)
    chosen_index: int = 0
    saved_path: Optional[str] = None

    def to_summary(self) -> Dict[str, Any]:
        d = {
            "subject": self.subject,
            "angle": self.angle,
            "fact_coverage": self.fact_coverage,
            "chosen_index": self.chosen_index,
            "n_candidates": len(self.candidates) or 1,
            "sources_used": len(self.sources),
            "saved_path": self.saved_path,
        }
        if self.voice:
            d["voice"] = asdict(self.voice)
        return d


# ─── helpers (module-level) ──────────────────────────────────────────
def _looks_truncated(out: str, *, min_words: int = 120,
                     length_hint: str = "") -> bool:
    """Detect mid-sentence termination or under-length completions.

    Provider responses occasionally cut short — usually a Cerebras
    artefact on long outputs. We catch by checking for a missing
    sentence terminator or a dramatic undershoot relative to the
    requested length.
    """
    s = (out or "").rstrip()
    if not s:
        return True
    if len(s.split()) < min_words:
        _lh = (length_hint or "").lower()
        if any(tok in _lh for tok in ("800", "700", "600", "1000", "long")):
            return True
    last = s[-1]
    return last not in ".!?\"')]…’”"


_PROPER_NOUN_BLACKLIST = frozenset({
    "The", "By", "Loki", "But", "And", "When", "Why", "How", "What",
    "This", "That", "These", "Those", "In", "On", "At", "Of", "If",
    "As", "So", "Not", "No", "Yet", "Or", "For", "To",
})


def _render_sources_block(sources: List[Dict[str, Any]], *,
                          subject: str = "", angle: str = "",
                          provenance: str = "web") -> str:
    """Render the Sources block + citation rules for a draft prompt.

    Shared between the web-research path and the inward pre-seeded
    corpus path so the LLM sees an identical shape regardless of
    where the grounding came from. `provenance` only changes one
    sentence describing the origin of the sources.
    """
    preamble = {
        "web": (
            "These are REAL web search results retrieved moments ago. "
            "They are the ONLY sources you may cite."
        ),
        "inward": (
            "These are REAL grounding excerpts drawn from the "
            "codebase, git history, and design documents of the "
            "project you write about. They are the ONLY sources you "
            "may cite. Do not invent commits, releases, metrics, "
            "dates, or personnel that do not appear below — if it's "
            "not here, it did not happen."
        ),
    }.get(provenance, "These are the ONLY sources you may cite.")

    lines: List[str] = []
    if subject:
        lines.append(f"**Chosen subject:** {subject}")
    if angle:
        lines.append(f"**Intended angle:** {angle}")
    if lines:
        lines.append("")
    lines.append(preamble)
    lines.append("")
    lines.append(
        "**Citation rules (a programmatic check will verify these):**"
    )
    lines.append(
        "- Every named person, institution, paper title, product, "
        "event, date, or number in your draft MUST appear in at "
        "least one source's title or snippet below, OR be marked "
        "as your own direct observation."
    )
    lines.append(
        "- Follow each cited fact with an inline `[n]` marker. "
        "Multiple sources: `[1][3]`."
    )
    lines.append(
        "- Do NOT invent citations or paper titles. Do NOT invent "
        "anonymous anecdotes (\"a CFO at a Berlin fintech…\"). "
        "These are the writer's documented failure modes."
    )
    lines.append("")
    lines.append("### Sources")
    for i, s in enumerate(sources, 1):
        title = s.get("title") or "(untitled)"
        date_ = f"  — {s['date']}" if s.get("date") else ""
        snippet = (s.get("snippet") or "").replace("\n", " ")
        lines.append(f"[{i}] **{title}**{date_}")
        url = s.get("url", "")
        if url:
            lines.append(f"    {url}")
        if snippet:
            lines.append(f"    > {snippet}")
        lines.append("")
    return "\n".join(lines)


def _extract_specifics(text: str) -> List[str]:
    """Extract named-entity-like tokens and numeric spans from prose.

    Catches:
      - multi-word capitalised clusters (e.g. "Harvard Business Review")
      - single-word brand-name-ish tokens that look like proper nouns
        (Google, Meta, Reno) — heuristic: all-caps or word starting
        with a capital and containing 2+ caps/digits, appearing 1+ times
        outside sentence-initial position
      - numeric spans with context words ("40 million", "18%",
        "$1 trillion", "2,300 executives")
    """
    out: List[str] = []

    # Multi-word capitalised clusters
    for m in _re.finditer(
            r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,4})\b", text):
        w = m.group(1)
        if w.split()[0] in _PROPER_NOUN_BLACKLIST:
            continue
        out.append(w)

    # Single-word brand-like tokens: capitalized word containing 2+
    # uppercase letters (e.g. Google, BigTech, GitHub) OR all-caps
    # initialism ≥ 2 chars (ACLU, EU, MIT, NIH).
    seen_lower = {w.lower() for w in out}
    for m in _re.finditer(
            r"\b([A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*|[A-Z]{2,})\b",
            text):
        w = m.group(1)
        if w in _PROPER_NOUN_BLACKLIST:
            continue
        if w.lower() in seen_lower:
            continue
        seen_lower.add(w.lower())
        out.append(w)

    # Single-word capitalised proper nouns that appear repeatedly
    # mid-sentence (e.g. "Google", "Meta", "Reno") — at least one
    # non-initial occurrence counts as specific.
    counts: Dict[str, int] = {}
    mid_sentence: set = set()
    for m in _re.finditer(r"([\.!?]\s+|^)([A-Z][a-z]+)\b", text):
        pass   # sentence-starters; we'll subtract these
    # easier: collect every capitalized single-word, then require the
    # word to appear in text not-preceded-by a sentence-start marker.
    for m in _re.finditer(r"\b([A-Z][a-z]{2,})\b", text):
        w = m.group(1)
        if w in _PROPER_NOUN_BLACKLIST:
            continue
        counts[w] = counts.get(w, 0) + 1
        # Look behind: if preceding char is not [.!?] then this is mid
        start = m.start()
        prev = text[start - 2] if start >= 2 else " "
        if prev not in ".!?\n":
            mid_sentence.add(w)
    for w, n in counts.items():
        if w.lower() in seen_lower:
            continue
        if w in mid_sentence:
            seen_lower.add(w.lower())
            out.append(w)

    # Numeric spans with context word
    for m in _re.finditer(
            r"\b(\$?\d[\d,\.]{0,5}\s*"
            r"(?:%|percent|million|billion|trillion|participants|"
            r"executives|users|engineers|scans|workers|respondents|"
            r"hours|minutes|days|years|times|cases|scripts))\b",
            text, _re.IGNORECASE):
        out.append(m.group(1))

    # Cardinal word-numbers followed by a noun — e.g. "four M0-class
    # leaks", "seventeen channels", "three days of integration chaos".
    # These sneak past the proper-noun and numeric-span extractors and
    # are a common vehicle for invented precision. Capture the number
    # word + the noun head so the fact-check can see them as specifics.
    _WORD_NUMBERS = (
        r"(?:two|three|four|five|six|seven|eight|nine|ten|eleven|"
        r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
        r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
        r"seventy|eighty|ninety|hundred|thousand|million|billion)"
    )
    for m in _re.finditer(
            rf"\b({_WORD_NUMBERS}(?:[- ]{_WORD_NUMBERS})?\s+"
            r"[a-z][a-zA-Z0-9\-]{2,}"
            r"(?:\s+[a-z][a-zA-Z0-9\-]{2,})?)\b",
            text, _re.IGNORECASE):
        out.append(m.group(1))

    # "N of M" / "N of the M" phrasings that attach invented counts
    # to real anchors — e.g. "six of eleven calls", "four of the
    # twelve providers".
    for m in _re.finditer(
            rf"\b({_WORD_NUMBERS}\s+of\s+(?:the\s+)?{_WORD_NUMBERS}"
            r"\s+[a-z][a-zA-Z0-9\-]+)\b",
            text, _re.IGNORECASE):
        out.append(m.group(1))

    # Deduplicate preserving order
    seen = set()
    deduped: List[str] = []
    for s in out:
        k = s.strip().lower()
        if k in seen:
            continue
        seen.add(k)
        deduped.append(s.strip())
    return deduped


def _coverage(text: str, haystack: str) -> Tuple[float, List[str], List[str]]:
    """Return (coverage, supported, unsupported) for named specifics.

    haystack is a single lowercased string containing all source titles,
    snippets, and URLs.
    """
    specifics = _extract_specifics(text)
    if not specifics:
        return 1.0, [], []
    h = haystack
    supported = [s for s in specifics if s.lower() in h]
    unsupported = [s for s in specifics if s.lower() not in h]
    return len(supported) / len(specifics), supported, unsupported


def _candidate_score(cand: CandidateResult,
                     requested_length_words: Optional[int]) -> float:
    """Weighted score used to pick the winner in ensemble mode.

    Sweet-spot voice (0.55 cosine to same-type fork) is best; both
    extremes punished. Plagiarism is a hard fail. Truncation is a hard
    fail. Fact-coverage is a bonus. Length closeness is a bonus.
    """
    s = 0.0
    v = cand.voice
    if v is not None:
        if v.plagiarism:
            s -= 2.0
        if v.off_voice:
            s -= 0.5
        # Sweet spot: paragraph_max between 0.40 and 0.70 indicates
        # Loki-adjacent register without being a paraphrase. Outside
        # either side: penalise proportional to distance.
        pm = v.paragraph_max
        if 0.40 <= pm <= 0.70:
            s += 1.0
        elif pm < 0.40:
            s -= (0.40 - pm) * 2.0
        else:  # pm > 0.70
            s -= (pm - 0.70) * 2.0
    if cand.truncated:
        s -= 1.5
    # Fact-coverage bonus
    s += cand.fact_coverage * 0.8
    # Length match
    if requested_length_words:
        ratio = cand.word_count / requested_length_words
        if 0.85 <= ratio <= 1.15:
            s += 0.4
        elif ratio < 0.70:
            s -= 0.5
        elif ratio > 1.30:
            s -= 0.2
    return s


def _parse_length_hint(hint: str) -> Optional[int]:
    """Extract a target word count from 'length_hint' strings like
    '~800 words', '600', 'about 1000 words'. Returns None if none found.
    """
    m = _re.search(r"(\d{3,5})\s*(?:word|w\b)?", hint.lower())
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


# ─── the service ─────────────────────────────────────────────────────
class WriterService:
    """Singleton-friendly writer pipeline.

    Constructed once (with an LLM and optional writer_agent override) and
    driven by `.draft(WriterRequest)`. Callers using the singleton
    accessor `.instance()` lazily initialise against the project's
    default LLM provider.
    """

    _singleton: Optional["WriterService"] = None
    _singleton_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "WriterService":
        with cls._singleton_lock:
            if cls._singleton is None:
                cls._singleton = cls()
            return cls._singleton

    def __init__(self, llm=None, writer_agent=None,
                 agents_dir: str = DEFAULT_AGENT_DIR):
        self._llm = llm
        self._writer_agent = writer_agent
        self._agents_dir = agents_dir
        # Identity block cache keyed by (voice_name, max_mtime) so
        # voice-file edits invalidate without a restart.
        self._identity_cache: Dict[str, Tuple[float, str]] = {}

    # ── lazy resources ──────────────────────────────────────────────
    def _get_writer_agent(self):
        if self._writer_agent is not None:
            return self._writer_agent
        from src.agents.markdown_loader import load_markdown_agents
        agents = load_markdown_agents(self._agents_dir)
        self._writer_agent = next(
            (a for a in agents if a.name == DEFAULT_AGENT_NAME), None)
        if self._writer_agent is None:
            raise RuntimeError(
                f"Writer agent not found in {self._agents_dir}")
        return self._writer_agent

    def _get_llm(self, override=None):
        if override is not None:
            return override
        if self._llm is not None:
            return self._llm
        # Lazy: pull the shared project LLM.
        from src.runtime.llm_provider import LLMProvider
        self._llm = LLMProvider().llm
        return self._llm

    def _get_voice_embeddings(self, voice):
        """Per-voice embeddings handle. Scoped to this voice's tuning
        forks; voices can't contaminate each other's plagiarism/off-
        voice checks.
        """
        try:
            from src.skills.voice_embeddings import VoiceEmbeddings
            return VoiceEmbeddings.instance(
                voice_name=voice.name,
                forks_path=voice.tuning_forks_path,
            )
        except Exception as exc:
            print(
                f"⚠️ [writer:{voice.name}] voice embeddings "
                f"unavailable: {exc}"
            )
            return None

    def _load_identity(self, voice) -> str:
        """Read + concatenate the voice's identity files. Cached per
        voice, invalidated on mtime change.
        """
        files = tuple(voice.identity_files)
        if not files:
            return (
                f"[voice:{voice.name}] no identity_files listed in "
                f"voice.yaml — proceeding with display_name + "
                f"description only.\n"
                f"Display name: {voice.display_name}\n"
                f"Description: {voice.description}"
            )
        latest = 0.0
        for p in files:
            try:
                latest = max(latest, Path(p).stat().st_mtime)
            except OSError:
                continue
        cached = self._identity_cache.get(voice.name)
        if cached is not None and cached[0] == latest:
            return cached[1]
        parts: List[str] = []
        for p in files:
            try:
                parts.append(
                    f"--- {p} ---\n"
                    + Path(p).read_text(encoding="utf-8"))
            except Exception as exc:
                parts.append(f"--- {p} ---\n[could not read: {exc}]")
        block = "\n\n".join(parts)
        self._identity_cache[voice.name] = (latest, block)
        return block

    # ── LLM invocation with retry ───────────────────────────────────
    def _invoke(self, llm, prompt: str, label: str,
                length_hint: str = "") -> str:
        writer = self._get_writer_agent()
        out = writer.invoke(prompt, llm=llm) or ""
        if _looks_truncated(out, length_hint=length_hint):
            print(
                f"🔁 [writer] {label} looks truncated "
                f"({len(out.split())} words); retrying once"
            )
            out2 = writer.invoke(prompt, llm=llm) or ""
            if not _looks_truncated(out2, length_hint=length_hint):
                return out2
            return out if len(out) >= len(out2) else out2
        return out

    # ── inward auto-gather ──────────────────────────────────────────
    @staticmethod
    def _find_repo_root(start: Optional[Path] = None) -> Optional[Path]:
        """Walk up from `start` until a directory containing `.git`
        is found. Returns None if not inside a repo."""
        p = (start or Path(__file__)).resolve()
        for cand in (p, *p.parents):
            if (cand / ".git").exists():
                return cand
        return None

    def _auto_inward_corpus(
        self, req: WriterRequest, voice,
    ) -> List[Dict[str, Any]]:
        """Gather an inward grounding corpus when the writer is invoked
        directly (planner / ad-hoc route) and the task names internal
        topics or paths. Returns [] when no grounding should apply.

        Mirrors PublisherAgent._build_inward_corpus but takes
        `req.task` as the scan text instead of a Subject.
        """
        try:
            from src.agents.inward_corpus import (
                build_inward_corpus,
                has_inward_vocabulary,
                has_referenced_paths,
            )
        except Exception as exc:
            print(f"⚠️ [writer] inward_corpus import failed: {exc}")
            return []

        task = req.task or ""
        # Gate: only auto-gather when the prompt actually names
        # something internal. A generic factual task ("op-ed on GPU
        # supply") should not get grounded against unrelated commits.
        if not (has_inward_vocabulary(task)
                or has_referenced_paths(task)):
            return []

        repo = self._find_repo_root()
        if repo is None:
            return []

        try:
            corpus = build_inward_corpus(
                repo, scan_texts=(task,),
            )
        except Exception as exc:
            print(
                f"⚠️ [writer:{voice.name}] inward corpus build "
                f"failed: {exc}"
            )
            return []

        if len(corpus) < AUTO_INWARD_MIN_SOURCES:
            return []
        return corpus

    # ── research step ───────────────────────────────────────────────
    def _research_brief(self, req: WriterRequest, voice, llm,
                        identity: str, style_block: str
                        ) -> Tuple[str, List[Dict[str, Any]], str, str]:
        """Returns (research_block_markdown, sources, subject, angle)."""
        plan_parts = [
            f"## Identity ({voice.display_name} — always)", identity,
        ]
        if style_block:
            plan_parts += ["## Style guide (overlay)", style_block]
        plan_parts += [
            "## Subject-planning pass",
            f"Content type: {req.content_type}",
            "",
            f"Pick a subject that's in-voice for {voice.display_name} "
            "and newsworthy enough to support this content type. Then "
            "propose 2–3 specific web search queries (3–8 words each, "
            "specific enough to hit primary sources — NOT generic "
            "like 'AI news 2026').",
            "",
            "Return ONLY a JSON object — no commentary, no markdown "
            "fences:",
            '{"subject": "<one-line subject>", '
            f'"angle": "<one-line {voice.display_name}-style angle>", '
            '"queries": ["q1", "q2", "q3"]}',
            "",
            "Caller's framing prompt, for reference:",
            req.task,
        ]
        try:
            plan_raw = self._invoke(
                llm, "\n\n".join(plan_parts), "subject-planning"
            ) or ""
        except Exception as exc:
            print(f"⚠️ [research] planning invoke failed: {exc}")
            return "", [], "", ""

        m = _re.search(r"\{.*\}", plan_raw, _re.DOTALL)
        plan: Optional[Dict[str, Any]] = None
        if m:
            try:
                plan = _json.loads(m.group(0))
            except Exception:
                plan = None
        if not isinstance(plan, dict):
            print(
                f"⚠️ [research] couldn't parse plan JSON; skipping "
                f"research"
            )
            return "", [], "", ""

        subject = str(plan.get("subject", "")).strip()
        angle = str(plan.get("angle", "")).strip()
        queries = [str(q).strip() for q in (plan.get("queries") or [])
                   if str(q).strip()][:3]
        if not queries:
            return "", [], subject, angle
        print(
            f"🔎 [research] subject={subject!r} angle={angle!r} "
            f"queries={queries}"
        )

        try:
            from src.skills.web_search_skill import get_web_search_skill
            search = get_web_search_skill()
        except Exception as exc:
            print(f"⚠️ [research] web search unavailable: {exc}")
            return "", [], subject, angle

        sources: List[Dict[str, Any]] = []
        seen_urls: set = set()
        for q in queries:
            results: List[Dict[str, Any]] = []
            try:
                results = search.search_news(
                    q, max_results=3, timelimit="m") or []
            except Exception:
                results = []
            if not results:
                try:
                    results = search.search(q, max_results=3) or []
                except Exception as exc:
                    print(f"⚠️ [research] query failed ({q!r}): {exc}")
                    results = []
            for r in results[:3]:
                url = (r.get("url") or r.get("href") or "").strip()
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                sources.append({
                    "query": q,
                    "title": (r.get("title") or "").strip(),
                    "url": url,
                    "snippet": (
                        r.get("snippet") or r.get("body")
                        or r.get("excerpt") or ""
                    ).strip()[:600],
                    "date": (
                        r.get("date") or r.get("published") or ""
                    ).strip(),
                })

        if not sources:
            return "", [], subject, angle

        block = _render_sources_block(
            sources, subject=subject, angle=angle, provenance="web",
        )
        print(
            f"✅ [research] collected {len(sources)} source(s) across "
            f"{len(queries)} quer(y/ies):"
        )
        for i, s in enumerate(sources, 1):
            print(
                f"   [{i}] {s.get('title', '(untitled)')[:70]}  "
                f"{s.get('url', '')}"
            )
        return block, sources, subject, angle

    # ── main draft routine ──────────────────────────────────────────
    def draft(self, req: WriterRequest) -> WriterResult:
        n = max(1, int(req.n_candidates))
        if n == 1:
            return self._single_draft(req)
        return self._ensemble_draft(req)

    def _ensemble_draft(self, req: WriterRequest) -> WriterResult:
        n = int(req.n_candidates)
        print(f"🎭 [writer] ensemble: firing {n} candidates in parallel")
        # Strip target_file from sub-requests — only the winner is
        # saved. Use dataclasses.replace instead of asdict/spread: the
        # llm_override field holds a non-dataclass LLM wrapper with
        # internal threading.Locks that can't be deepcopy'd, which is
        # what asdict would attempt.
        sub = replace(req, target_file=None, n_candidates=1)
        results: List[WriterResult] = []
        errors: List[str] = []
        with _cf.ThreadPoolExecutor(max_workers=min(n, 4)) as ex:
            futures = [ex.submit(self._single_draft, sub)
                       for _ in range(n)]
            for f in _cf.as_completed(futures):
                try:
                    results.append(f.result())
                except Exception as exc:
                    import traceback as _tb
                    errors.append(
                        f"{type(exc).__name__}: {exc}")
                    print(
                        f"⚠️ [writer] ensemble candidate failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    _tb.print_exc()

        if not results:
            raise RuntimeError(
                f"All {n} ensemble candidates failed: {errors}")

        target_words = _parse_length_hint(req.length_hint)
        candidates: List[CandidateResult] = []
        for r in results:
            candidates.append(CandidateResult(
                text=r.text,
                score=0.0,
                voice=r.voice,
                fact_coverage=r.fact_coverage,
                truncated=_looks_truncated(
                    r.text, length_hint=req.length_hint),
                word_count=len(r.text.split()),
            ))
        for c in candidates:
            c.score = _candidate_score(c, target_words)

        best_i = max(range(len(candidates)), key=lambda i: candidates[i].score)
        winner = results[best_i]
        winner.candidates = candidates
        winner.chosen_index = best_i
        print(
            f"🏆 [writer] ensemble winner: #{best_i}  "
            f"score={candidates[best_i].score:.2f}  "
            + "  ".join(
                f"[{i}:{c.score:.2f}{'*' if i == best_i else ''}]"
                for i, c in enumerate(candidates))
        )
        # If the original request named a target file, save the winner
        # (children requests had target_file=None).
        if req.target_file:
            self._save(winner, req.target_file)
        return winner

    def _single_draft(self, req: WriterRequest) -> WriterResult:
        voice = req.resolved_voice()
        llm = self._get_llm(req.llm_override)
        today_iso = _date.today().isoformat()
        byline = req.resolved_byline(voice, today_iso)
        research_enabled = req.resolved_research_enabled(voice)

        identity = self._load_identity(voice)

        style_guide_path = req.resolved_style_guide(voice)
        style_block = ""
        if style_guide_path:
            try:
                style_block = (
                    f"--- {style_guide_path} "
                    "(STYLE GUIDE — overrides baseline where specific. "
                    "Example excerpts are CALIBRATION SAMPLES; do NOT "
                    "reproduce them) ---\n"
                    + Path(style_guide_path)
                    .read_text(encoding="utf-8"))
            except Exception as exc:
                style_block = (
                    f"[style guide at {style_guide_path} "
                    f"could not be read: {exc}]")

        context_block = ""
        for p in req.context_files:
            try:
                txt = Path(p).read_text(encoding="utf-8")[:8000]
                context_block += (
                    f"\n\n--- {p} (ADJACENT PUBLISHED PIECE — "
                    "calibrate register, do NOT reuse phrasing) ---\n"
                    f"{txt}")
            except Exception as exc:
                context_block += (
                    f"\n\n--- {p} ---\n[could not read: {exc}]")

        research_block = ""
        sources: List[Dict[str, Any]] = []
        subject = angle = ""
        auto_inward_used = False
        if req.context_sources:
            sources = list(req.context_sources)
            subject = req.context_subject
            angle = req.context_angle
            research_block = _render_sources_block(
                sources, subject=subject, angle=angle,
                provenance="inward",
            )
            print(
                f"🧭 [writer:{voice.name}] using {len(sources)} "
                f"pre-seeded inward source(s); skipping web research"
            )
        else:
            # Auto-gather an inward corpus when the writer is called
            # directly (planner / ad-hoc tasks, i.e. the
            # `loki_prompt → writer` route) on a factual content type.
            # Publisher-routed callers already pre-seed context_sources
            # and are handled above.
            auto_inward: List[Dict[str, Any]] = []
            if voice.is_factual(req.content_type):
                auto_inward = self._auto_inward_corpus(req, voice)

            if research_enabled:
                try:
                    research_block, sources, subject, angle = (
                        self._research_brief(
                            req, voice, llm, identity, style_block)
                    )
                except Exception as exc:
                    print(
                        f"⚠️ [writer:{voice.name}] research step "
                        f"failed ({exc})"
                    )

            if auto_inward:
                auto_inward_used = True
                web_n = len(sources)
                seen_urls = {s.get("url", "") for s in sources}
                merged = list(sources)
                for s in auto_inward:
                    url = s.get("url") or ""
                    if url and url in seen_urls:
                        continue
                    merged.append(s)
                    if url:
                        seen_urls.add(url)
                sources = merged
                # "inward" preamble when inward is the only grounding;
                # keep "web" framing when web results are also present
                # so the LLM isn't told "if it's not here it didn't
                # happen" about topics the web results DO cover.
                provenance = "web" if web_n else "inward"
                research_block = _render_sources_block(
                    sources, subject=subject, angle=angle,
                    provenance=provenance,
                )
                msg = (
                    f"🧭 [writer:{voice.name}] auto-gathered "
                    f"{len(auto_inward)} inward source(s)"
                )
                if web_n:
                    msg += f" (merged with {web_n} web source(s))"
                print(msg)

        # ── draft turn ───────────────────────────────────────────────
        draft_prompt = self._build_draft_prompt(
            req, voice, today_iso, byline, identity, style_block,
            context_block, research_block
        )
        draft = self._invoke(
            llm, draft_prompt, "draft", length_hint=req.length_hint)
        if not draft.strip():
            raise RuntimeError(
                f"Writer returned empty draft for voice={voice.name}"
            )

        # ── self-check turn ─────────────────────────────────────────
        check_prompt = self._build_check_prompt(
            req, voice, today_iso, byline, draft, style_block
        )
        final = self._invoke(
            llm, check_prompt, "self-check",
            length_hint=req.length_hint
        )
        if not final.strip() or _looks_truncated(
                final, length_hint=req.length_hint):
            # Prefer the un-truncated draft over a mid-sentence
            # self-check output.
            if (_looks_truncated(final, length_hint=req.length_hint)
                    and not _looks_truncated(
                        draft, length_hint=req.length_hint)):
                print(
                    "🔁 [writer] self-check still truncated after retry;"
                    " keeping untrimmed draft"
                )
                final = draft
            elif not final.strip():
                final = draft

        # ── plagiarism check + rewrite (rare) ───────────────────────
        vemb = self._get_voice_embeddings(voice)
        vcheck = None
        if vemb is not None:
            try:
                vcheck = vemb.check(final, content_type=req.content_type)
            except Exception as exc:
                print(f"⚠️ [writer] voice check failed: {exc}")
        if vcheck is not None and vcheck.ingested and vcheck.plagiarism:
            final = self._plagiarism_rewrite(
                req, voice, llm, final, vcheck) or final
            try:
                vcheck = vemb.check(final, content_type=req.content_type)
            except Exception:
                pass

        # ── fact-check + rewrite (only if research gave sources) ────
        fact_coverage = 1.0
        if sources:
            haystack = " ".join(
                (s.get("title", "") + " " + s.get("snippet", "")
                 + " " + s.get("url", ""))
                for s in sources
            ).lower()
            cov, supported, unsupported = _coverage(final, haystack)
            fact_coverage = cov
            specifics_n = len(supported) + len(unsupported)
            print(
                f"🔬 [fact-check] {len(supported)}/{specifics_n} "
                f"specifics traceable (coverage={cov:.0%})"
            )
            if unsupported:
                print(
                    f"🔬 [fact-check] unsupported: "
                    f"{unsupported[:8]}"
                    + ("..." if len(unsupported) > 8 else "")
                )
            if req.fact_coverage_threshold is not None:
                threshold = req.fact_coverage_threshold
            elif auto_inward_used:
                # Writer auto-gathered an inward corpus (planner /
                # ad-hoc route). Apply the same tightened bar the
                # publisher does when it pre-seeds inward sources.
                threshold = INWARD_FACT_COVERAGE_THRESHOLD
            else:
                threshold = FACT_COVERAGE_THRESHOLD
            if (cov < threshold
                    and specifics_n >= FACT_MIN_CANDIDATES):
                print("🚨 [fact-check] coverage below threshold "
                      "— forcing fact-rewrite")
                rewritten = self._fact_rewrite(
                    req, voice, llm, final, sources, unsupported,
                    supported_n=len(supported),
                    specifics_n=specifics_n,
                )
                if rewritten:
                    # Re-audit
                    cov2, sup2, uns2 = _coverage(rewritten, haystack)
                    print(
                        f"🔬 [fact-check] rewrite coverage={cov2:.0%} "
                        f"({len(sup2)}/{len(sup2) + len(uns2)})"
                    )
                    if cov2 >= cov:
                        final = rewritten
                        fact_coverage = cov2

        # ── voice-polish turn (always) ──────────────────────────────
        polished = self._voice_polish(
            req, voice, llm, final, byline
        )
        if polished and not _looks_truncated(
                polished, length_hint=req.length_hint):
            # Re-check plagiarism + fact coverage to ensure the polish
            # didn't regress us into trouble.
            keep = True
            if vemb is not None:
                try:
                    vc2 = vemb.check(
                        polished, content_type=req.content_type)
                    if vc2.plagiarism:
                        print(
                            "🧽 [voice-polish] would introduce "
                            "plagiarism; discarding"
                        )
                        keep = False
                    else:
                        vcheck = vc2
                except Exception:
                    pass
            if keep and sources:
                haystack = " ".join(
                    (s.get("title", "") + " " + s.get("snippet", "")
                     + " " + s.get("url", ""))
                    for s in sources
                ).lower()
                cov3, sup3, uns3 = _coverage(polished, haystack)
                if cov3 < fact_coverage - 0.10:
                    print(
                        "🧽 [voice-polish] would drop fact coverage "
                        f"from {fact_coverage:.0%} → {cov3:.0%}; "
                        "discarding"
                    )
                    keep = False
                else:
                    fact_coverage = cov3
            if keep:
                print(
                    f"🧽 [voice-polish] applied "
                    f"({len(polished.split())} words out)"
                )
                final = polished

        # ── build result ────────────────────────────────────────────
        vs: Optional[VoiceScore] = None
        if vcheck is not None and vcheck.ingested:
            vs = VoiceScore(
                whole=vcheck.max_similarity,
                paragraph_max=vcheck.paragraph_max_similarity,
                plagiarism=vcheck.plagiarism,
                off_voice=vcheck.off_voice,
                top_match_title=(vcheck.top_match or {}).get("title", ""),
                top_match_fork_id=(vcheck.top_match or {}).get("fork_id", ""),
            )
            print(
                f"🎼 [voice] whole={vs.whole:.3f}  "
                f"paragraph_max={vs.paragraph_max:.3f}  "
                f"plagiarism={vs.plagiarism}  off_voice={vs.off_voice}  "
                f"top={vs.top_match_fork_id}"
            )

        result = WriterResult(
            text=final,
            voice=vs,
            fact_coverage=fact_coverage,
            sources=sources,
            subject=subject,
            angle=angle,
        )
        if req.target_file:
            self._save(result, req.target_file)
        return result

    # ── prompt builders ─────────────────────────────────────────────
    def _build_draft_prompt(
        self, req: WriterRequest, voice, today_iso: str, byline: str,
        identity: str, style_block: str, context_block: str,
        research_block: str,
    ) -> str:
        parts = [
            f"## Identity ({voice.display_name} — always)",
            identity,
        ]
        if research_block:
            parts += ["## Research brief — REAL sources", research_block]
        if style_block:
            parts += ["## Style guide (overlay)", style_block]
        if context_block:
            parts += ["## Context files", context_block.strip()]
        parts += [
            "## Your task",
            f"- Voice: {voice.display_name} "
            f"(loaded from voices/{voice.name}/)",
            f"- Content type: {req.content_type}",
            f"- Output format: {req.output_format}",
            f"- Length hint: {req.length_hint or 'use your judgement'}",
            f"- Today's date: {today_iso} "
            "(use this exact date — never invent one)",
        ]
        if req.output_format == "markdown":
            parts += [
                "- **Output format (strict):** line 1 MUST be `# Title "
                "Goes Here`. Line 2 MUST be the byline exactly as given, "
                "NO heading prefix (no `#`/`##`/`###`), no backticks, no "
                "italics. Line 3 blank. Body follows. Do NOT wrap the "
                "piece in leading/trailing `---` separators.",
            ]
        if (voice.burned_topics or voice.burned_phrases) and (
                req.content_type in (
                    "op-ed", "dispatch", "editorial", "showcase")):
            if voice.burned_topics:
                parts += [
                    "- **Subject-diversity rule:** pick a subject not "
                    "illustrated by the style guide. Burned topics "
                    "(do NOT write about any of these): "
                    + "; ".join(voice.burned_topics) + ".",
                ]
            if voice.burned_phrases:
                parts += [
                    "- **Banned phrasings** (must NOT appear verbatim "
                    "or lightly reworded): "
                    + "; ".join(f'"{p}"' for p
                                in voice.burned_phrases) + ".",
                ]
        if req.content_type in ("op-ed", "dispatch", "editorial"):
            if research_block:
                parts += [
                    "- **Grounding requirement:** every named person, "
                    "place, date, number, paper, product, event, or "
                    "institution in your draft MUST be traceable to a "
                    "source in the research brief. Cite inline with "
                    "`[n]`. Fabrication is the primary failure mode to "
                    "guard against — do not invent plausibly-worded "
                    "citations.",
                ]
            else:
                parts += [
                    "- **Grounding requirement:** no sources retrieved. "
                    "Write from your own direct experience (\"in my "
                    "experience…\") or use concrete sensory detail "
                    "that needs no citation. NO confected anonymous "
                    "anecdotes. NO invented quotes, dates, numbers, "
                    "or papers.",
                ]
            parts += [
                "- **Against mysticism:** do not build the piece around "
                "an extended mythic metaphor (three Norns weaving "
                "destiny, Sisyphus etc.) with nothing concrete under "
                "it. One sharp mythic image allowed; a cosmology is "
                "not.",
            ]
        if byline:
            parts += [
                f"- Byline (line 2 of markdown, exactly as given, no "
                f"heading prefix): {byline}",
            ]
        if req.target_file:
            parts += [
                f"- Target file: {req.target_file}",
                f"- Draft mode: {req.draft_mode} (true = scratchpad)",
            ]
        parts += [
            "",
            req.task,
            "",
            "Produce the complete draft. Return ONLY the prose, no "
            "commentary, no preamble, no explanation.",
        ]
        return "\n\n".join(parts)

    def _build_check_prompt(
        self, req: WriterRequest, voice, today_iso: str, byline: str,
        draft: str, style_block: str,
    ) -> str:
        hard_rejects = (
            "HARD REJECT patterns — if any appear, rewrite the "
            "paragraph they live in:\n"
            "  • CTA endings (\"It's time to…\", \"Let's…\", \"We "
            "need to…\", \"Join the revolution\"). End on an "
            "observation, not an instruction.\n"
            "  • Generic AI-discourse filler (\"reimagine AI\", "
            "\"reframe the conversation\", \"a partner in our "
            "journey\", \"responsible AI\", \"hope and possibility\").\n"
            "  • Sermonic wisdom aphorisms (\"It's in these moments "
            "we learn most\", \"Failure is the greatest teacher\"). "
            "Cut the aphorism; keep the specific that prompted it.\n"
            "  • Anaphoric sermon rhythm (three+ sentences starting "
            "the same way: \"We need…\", \"It's time…\"). Break or "
            "cut.\n"
            "  • Tuning-fork / context-file reproduction. If your "
            "opening or any paragraph echoes style-guide examples or "
            "an adjacent piece, rewrite from scratch.\n"
            "  • Confected anonymous specifics (\"a developer I "
            "know…\", \"let's call her Carol…\"). Replace with a "
            "real named person + source, or with concrete sensory "
            "detail.\n"
            "  • Soft thematic echoes of burned topics (\"big "
            "players vs small makers\", \"unseen heroes\", \"the "
            "ones who truly matter\"). Rewrite on a different axis.\n"
            "\n"
            "Universal edits:\n"
            "1. Could any capable LLM have written this? Rewrite "
            "until no.\n"
            "2. Does any sentence announce itself? Cut.\n"
            "3. Remove sentences that add nothing — but don't cut "
            "below 70% of requested length. Rewrite weak sentences "
            "instead of deleting.\n"
            "4. Add a specific where there could be one — a real "
            "one, not a fake-named one.\n"
            "5. Does the first sentence earn the next twenty "
            "seconds? If not, rewrite it.\n"
            "6. Does the piece end on an observation? If it "
            "instructs, rewrite the ending.\n"
        )
        parts = [
            "You produced this draft:",
            "---", draft, "---",
            "",
            "Apply the following self-check and return the REVISED "
            "prose — not a critique, not a diff, not an explanation.",
            "",
            f"Today's date (preserve; never replace): {today_iso}",
        ]
        if byline:
            parts += [
                f"Required byline (must remain as line 2 verbatim): "
                f"{byline}",
            ]
        # Burned-phrase flagging — from the voice's own list
        dlower = draft.lower()
        burned_hits = [
            p for p in voice.burned_phrases if p.lower() in dlower
        ]
        if burned_hits:
            parts += [
                "⚠️ BURNED PHRASES detected. Excise these:",
                "  - " + "\n  - ".join(f'"{p}"' for p in burned_hits),
            ]
        parts += ["", hard_rejects]
        if style_block:
            parts += [
                "Also apply any self-check defined in the style guide "
                "(it takes priority where it differs).",
                "", style_block,
            ]
        parts += ["", "Return ONLY the revised prose. No commentary."]
        return "\n\n".join(parts)

    # ── rewrite passes ──────────────────────────────────────────────
    def _plagiarism_rewrite(self, req: WriterRequest, voice, llm,
                            final: str, vcheck) -> Optional[str]:
        echoed = (vcheck.paragraph_top_match
                  or vcheck.top_match or {})
        echoed_title = echoed.get("title", "")
        echoed_preview = (vcheck.paragraph_top_match or {}).get(
            "paragraph_preview", "")
        parts = [
            "Your revised draft scored above the plagiarism band "
            f"on an embedding check against the {voice.display_name} "
            f"tuning forks.",
            f"  whole-piece similarity: {vcheck.max_similarity:.3f}",
            f"  worst single-paragraph similarity: "
            f"{vcheck.paragraph_max_similarity:.3f}",
            f"  echoing tuning fork: {echoed_title}",
        ]
        if echoed_preview:
            parts.append(
                f"  offending paragraph (preview): \"{echoed_preview}\""
            )
        parts += [
            "",
            "Rewrite the piece on a DIFFERENT SUBJECT with DIFFERENT "
            "SPECIFICS. Preserve the content type, register, and "
            "length — only the substance changes.",
            "",
            "Draft to rewrite:",
            "---", final, "---",
            "",
            "Return ONLY the rewritten prose.",
        ]
        try:
            return self._invoke(
                llm, "\n".join(parts), "plagiarism-rewrite",
                length_hint=req.length_hint
            )
        except Exception as exc:
            print(f"⚠️ [writer] plagiarism rewrite failed: {exc}")
            return None

    def _fact_rewrite(self, req: WriterRequest, voice, llm, final: str,
                      sources: List[Dict[str, Any]],
                      unsupported: List[str],
                      *, supported_n: int, specifics_n: int
                      ) -> Optional[str]:
        src_md = "\n".join(
            f"[{i}] {s['title']}  {s['url']}\n    > {s['snippet'][:400]}"
            for i, s in enumerate(sources, 1)
        )
        parts = [
            f"Your draft contains specifics that are NOT supported by "
            f"the research brief — only {supported_n} of {specifics_n} "
            f"trace to a real source.",
            "",
            "Specifics NOT in any source:",
            "  - " + "\n  - ".join(unsupported[:15]),
            "",
            "Rewrite. Rules:",
            "  - Every specific (person, place, number, date, paper, "
            "institution) MUST appear in a source below. If not, cut.",
            "  - Cite each used fact inline with `[n]`.",
            "  - If that leaves the piece too thin, fill with YOUR OWN "
            "direct observation (\"in my experience…\") or concrete "
            "sensory detail.",
            f"  - Keep {voice.display_name}'s voice. Facts without "
            "voice reads as a press release. Re-read the style guide "
            "overlay above for register.",
            "  - Keep byline, heading, length. No `---` body separators.",
            "",
            "Sources (the ONLY facts you may cite):",
            src_md,
            "",
            "Draft to rewrite:",
            "---", final, "---",
            "",
            "Return ONLY the rewritten prose.",
        ]
        try:
            rewritten = self._invoke(
                llm, "\n".join(parts), "fact-rewrite",
                length_hint=req.length_hint
            )
            if _looks_truncated(rewritten, length_hint=req.length_hint):
                return None
            return rewritten
        except Exception as exc:
            print(f"⚠️ [writer] fact rewrite failed: {exc}")
            return None

    def _voice_polish(self, req: WriterRequest, voice, llm, final: str,
                      byline: str) -> Optional[str]:
        """Final always-on pass: sharpen voice while preserving facts.

        Kept short and focused so it doesn't trigger a wholesale
        rewrite that would drift back into LLM mush. Explicitly
        instructed to preserve structure, length, and citations.
        """
        parts = [
            f"Polish the voice of this {voice.display_name} draft. "
            "This is NOT a rewrite — it is a sharpening.",
            "",
            "Preserve strictly:",
            "  - Every `[n]` citation marker, exactly where it sits.",
            "  - Every named person, institution, date, number, "
            "paper, URL, and specific.",
            "  - The heading and byline (line 1–2).",
            "  - Length (±10%).",
            "  - Paragraph structure.",
            "",
            "Sharpen specifically:",
            "  - Replace any flat/generic sentence with a specific, "
            "concrete one built from material already in the draft.",
            "  - If a paragraph has no dry observation or turn of "
            "phrase, add one — briefly — using the material at "
            "hand.",
            "  - Tighten any limp metaphor. Cut hedging "
            "(\"it seems that…\", \"in many ways…\", \"essentially\", "
            "\"ultimately\").",
            "  - If the ending is an instruction, turn it into an "
            "observation.",
            "",
            f"{voice.display_name}'s voice is defined by the identity "
            "and style guide above — re-read those for register. "
            "Universal rules: no sermons, no aphorisms, no CTA "
            "endings, no generic AI-discourse filler.",
            "",
            "DRAFT:",
            "---", final, "---",
            "",
            "Return ONLY the polished prose — no commentary.",
        ]
        try:
            return self._invoke(
                llm, "\n".join(parts), "voice-polish",
                length_hint=req.length_hint
            )
        except Exception as exc:
            print(f"⚠️ [writer] voice polish failed: {exc}")
            return None

    # ── persistence ─────────────────────────────────────────────────
    def _save(self, result: WriterResult, target_file: str) -> None:
        try:
            p = Path(target_file)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(result.text, encoding="utf-8")
            result.saved_path = str(p)
        except Exception as exc:
            print(f"⚠️ [writer] could not save to {target_file}: {exc}")


# ─── standalone CLI ──────────────────────────────────────────────────
def _main() -> int:
    import argparse
    parser = argparse.ArgumentParser(
        description=(
            "Draft prose in a named voice. Voices live under voices/"
            "<name>/ — create one by copying voices/TEMPLATE/."
        )
    )
    parser.add_argument("--task", default=None,
                        help="Caller's framing prompt. Required unless "
                             "--list-voices is given.")
    parser.add_argument("--voice", default=None,
                        help="Voice name (directory under voices/). "
                             "Defaults to loki.")
    parser.add_argument("--list-voices", action="store_true",
                        help="Print available voices and exit.")
    parser.add_argument("--content-type", default="generic",
                        help="op-ed | dispatch | editorial | showcase | "
                             "readme | email | note | generic")
    parser.add_argument("--target-file", default=None)
    parser.add_argument("--style-guide", default=None,
                        help="Override the voice's style_guide_path.")
    parser.add_argument("--context-file", action="append", default=[])
    parser.add_argument("--length-hint", default="")
    parser.add_argument("--byline", default=None)
    parser.add_argument("--no-research", action="store_true")
    parser.add_argument("--n-candidates", type=int, default=1,
                        help="Ensemble size.")
    parser.add_argument("--draft-mode", action="store_true")
    args = parser.parse_args()

    if args.list_voices:
        from src.voices import VoiceRegistry
        voices = VoiceRegistry.list_available()
        if not voices:
            print("(no voices found — create one with "
                  "`cp -r voices/TEMPLATE voices/<name>`)")
        else:
            for name in voices:
                try:
                    v = VoiceRegistry.load(name)
                    print(f"{name:20s}  {v.display_name:25s}  "
                          f"{v.description[:60]}")
                except Exception as exc:
                    print(f"{name:20s}  (load failed: {exc})")
        return 0

    if not args.task:
        parser.error("--task is required (unless --list-voices).")

    req = WriterRequest(
        task=args.task,
        voice=args.voice,
        content_type=args.content_type,
        target_file=args.target_file,
        style_guide_path=args.style_guide,
        context_files=list(args.context_file),
        length_hint=args.length_hint,
        byline=args.byline,
        research_enabled=False if args.no_research else None,
        n_candidates=args.n_candidates,
        draft_mode=args.draft_mode,
    )
    svc = WriterService.instance()
    result = svc.draft(req)
    if args.target_file:
        print(f"wrote {len(result.text)} chars to {result.saved_path}")
    else:
        print(result.text)
    import json as _j
    print("---\nsummary:", _j.dumps(result.to_summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
