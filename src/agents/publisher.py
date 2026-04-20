"""
Publisher Agent — owns the loki-site daily-dispatch workflow end-to-end.

Unlike `writer` (single prose file) or `pipeline` (code generation), the
publisher's job is intrinsically multi-step:

  1. Gather inward context (recent git log + session memory)
  2. Pick 1 headliner + 1-3 listing subjects
  3. Draft each via WriterService for voice-quality prose
  4. Write .md files with YAML frontmatter to loki-site/articles/news/
  5. Run `npm run build` in loki-site/
  6. Run loki-site/scripts/deploy-site.sh

Designed to be invoked via the scheduler's `agent` action_type so the
workflow does not depend on Loki's planner routing to the single-file
writer. The scheduler calls `runtime.dispatch_agent("publisher", prompt)`
which lands in runtime_wrapper.dispatch_agent's publisher branch, which
calls PublisherAgent.run().

The caller prompt (the existing loki_prompt payload) is used as a
"runbook" — the publisher's code follows the same steps in-process.
Loki's voice lives in WriterService (which reads Loki.yaml / önd.yaml /
VOICE.md); her agency lives in the LLM calls the publisher makes for
subject selection.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(s: str) -> str:
    out = _SLUG_RE.sub("-", (s or "").lower()).strip("-")
    # cap slug length so filenames stay readable
    return out[:60] or "untitled"


def _shell(cmd: str, cwd: Optional[Path] = None, timeout: int = 600) -> Dict[str, Any]:
    """Run a shell command, capture stdout/stderr, return a dict.

    Never raises; caller inspects `exit_code` / `stderr`.
    """
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as e:
        return {
            "exit_code": -1,
            "stdout": e.stdout or "",
            "stderr": f"[timeout after {timeout}s] {e.stderr or ''}",
        }
    except Exception as e:
        return {"exit_code": -1, "stdout": "", "stderr": repr(e)}


@dataclass
class Subject:
    """Subject descriptor for a single article.

    Fields map 1:1 onto the frontmatter we emit, plus `angle` which is
    used as a hint to the writer but not persisted in frontmatter.
    """
    slug: str
    kind: str                     # "headliner" or "listing"
    category: str                 # e.g. "AGI Watch"
    title: str
    angle: str = ""
    attribution: str = "filed from the outside world"
    source: str = "outside"       # "outside" or "inward"


@dataclass
class PublishResult:
    written: List[str] = field(default_factory=list)
    build_ok: bool = False
    deploy_ok: bool = False
    notes: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "written": self.written,
            "build_ok": self.build_ok,
            "deploy_ok": self.deploy_ok,
            "notes": self.notes,
            "errors": self.errors,
        }


EmitFn = Callable[[str, str], None]  # (level, message)


class PublisherAgent:
    """End-to-end loki-site daily-dispatch publisher."""

    # Guardrails
    MAX_ARTICLES_PER_RUN = 4            # 1 headliner + up to 3 listings
    DEFAULT_CATEGORIES = [
        "AGI Watch",
        "Research",
        "Policy",
        "Infrastructure",
        "Safety · Model Behavior",
    ]

    def __init__(
        self,
        repo_root: Path,
        *,
        llm=None,
        voice_name: str = "loki",
        style_guide_path: Optional[str] = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.site_dir = self.repo_root / "loki-site"
        self.news_dir = self.site_dir / "articles" / "news"
        self.voice_name = voice_name
        self.style_guide_path = style_guide_path or str(self.site_dir / "VOICE.md")
        self._llm = llm

    # ── Public API ──────────────────────────────────────────────────────

    def run(
        self,
        prompt: str,
        *,
        emit: Optional[EmitFn] = None,
        today: Optional[date] = None,
        max_articles: Optional[int] = None,
    ) -> PublishResult:
        """Execute the full dispatch workflow. Never raises."""
        emit = emit or (lambda lvl, msg: None)
        result = PublishResult()
        today = today or date.today()
        n_cap = min(max_articles or self.MAX_ARTICLES_PER_RUN,
                    self.MAX_ARTICLES_PER_RUN)

        try:
            self.news_dir.mkdir(parents=True, exist_ok=True)
            emit("info", f"📰 Publisher: drafting dispatch for {today.isoformat()}")

            # 1. Flush any pending commits (best-effort, as the prompt specifies)
            flush = _shell(
                "loki-site/scripts/deploy-site.sh --push-only",
                cwd=self.repo_root,
                timeout=120,
            )
            if flush["exit_code"] != 0:
                # Non-fatal — "nothing to push" returns 0, other failures
                # are flagged but we continue.
                result.notes.append(f"push-only exit={flush['exit_code']}")

            # 2. Gather context
            inward = self._gather_inward_context(since_hours=36)
            emit("info",
                 f"📰 Inward context: {len(inward['commits'])} commits, "
                 f"{len(inward['recent_tasks'])} recent tasks")

            # 3. Pick subjects (1 headliner candidate + 1-3 listings)
            subjects = self._pick_subjects(
                runbook=prompt,
                inward=inward,
                today=today,
                max_total=n_cap,
            )
            if not subjects:
                result.errors.append("no subjects chosen")
                emit("warn", "📰 Publisher: no subjects chosen; aborting")
                return result
            emit("info", f"📰 Chose {len(subjects)} subject(s): "
                         f"{[s.slug for s in subjects]}")

            # 4. Draft + write each article
            for s in subjects:
                path = self._draft_and_write(s, today=today, emit=emit)
                if path:
                    result.written.append(str(path))

            if not result.written:
                result.errors.append("no articles written")
                emit("warn", "📰 Publisher: no articles written; aborting build")
                return result

            # 5. Build
            emit("info", "📰 Running npm run build…")
            build = _shell(
                "npm run build",
                cwd=self.site_dir,
                timeout=180,
            )
            if build["exit_code"] == 0:
                result.build_ok = True
            else:
                result.errors.append(
                    f"npm build failed (exit {build['exit_code']}): "
                    f"{(build['stderr'] or build['stdout'])[-400:]}"
                )
                emit("error", f"📰 Build failed: {result.errors[-1]}")
                return result

            # 6. Deploy
            emit("info", "📰 Running deploy-site.sh…")
            deploy = _shell(
                "loki-site/scripts/deploy-site.sh",
                cwd=self.repo_root,
                timeout=300,
            )
            if deploy["exit_code"] == 0:
                result.deploy_ok = True
                emit("info", "✅ Publisher: deploy complete")
            else:
                result.errors.append(
                    f"deploy failed (exit {deploy['exit_code']}): "
                    f"{(deploy['stderr'] or deploy['stdout'])[-400:]}"
                )
                emit("error", f"📰 Deploy failed: {result.errors[-1]}")

        except Exception as e:
            result.errors.append(f"publisher exception: {type(e).__name__}: {e}")
            emit("error", f"📰 Publisher exception: {e}")
        return result

    # ── Context gathering ──────────────────────────────────────────────

    _DOC_PATH_RE = re.compile(
        r"(?:(?<=[\s\"'(])|^)"
        r"((?:docs|loki-site|src)/[A-Za-z0-9_./\-]+?\.(?:md|yaml|py))"
        r"(?=[\s\"'.,;:)]|$)"
    )

    # Vocabulary that names something internal to Foci. When a subject
    # the LLM labelled `source: outside` contains any of these tokens,
    # we reclassify it as inward: web search will find nothing
    # relevant, the fact-check will skip on an empty haystack, and the
    # LLM will invent. Reclassifying forces the inward-corpus path so
    # the piece is grounded against git + design docs instead.
    _INWARD_VOCAB_RE = re.compile(
        r"\b("
        r"valhalla|loki|foci|heimdall|self[_-]modify|learner|coder|"
        r"planner|tester|architect|researcher|publisher|"
        r"call[_-]context|observation[_\s-]?log|miner|proactivity|"
        r"task[_-]slug|sub[_-]project|out[/_]node|pa[_-]runtime|"
        r"writer[_\s-]?pipeline|önd|scheduler"
        r")\b",
        re.IGNORECASE,
    )

    def _looks_inward(self, subject: Subject) -> bool:
        """Detect branded-subject bypass: subject labelled outward but
        clearly about an internal Foci topic.
        """
        for field_ in (subject.title or "", subject.slug or "",
                       subject.angle or "", subject.category or ""):
            if self._INWARD_VOCAB_RE.search(field_):
                return True
        return False

    def _build_inward_corpus(
        self,
        subject: Subject,
        *,
        since_hours: int = 36,
    ) -> List[Dict[str, Any]]:
        """Assemble grounding 'sources' for an inward draft.

        Returns entries shaped like writer_pipeline's web-research
        sources (title/url/snippet/date) so the writer's existing
        fact-check path can run without branching.

        Sources gathered:
          1. Git commits on main since `since_hours` hours ago —
             subject line as title, full body as snippet, short sha
             as url, commit date as date.
          2. Design / source files whose paths appear verbatim in
             the subject's angle or title — loaded as a single
             source each (first ~2000 chars of content as snippet).
        """
        sources: List[Dict[str, Any]] = []

        # 1. Commits (rich: subject, body, sha, date)
        git = _shell(
            f'git log --since="{since_hours} hours ago" main '
            "--format=%H%x1f%s%x1f%cs%x1f%b%x1e",
            cwd=self.repo_root,
            timeout=20,
        )
        if git["exit_code"] == 0 and git["stdout"].strip():
            for entry in git["stdout"].split("\x1e"):
                entry = entry.strip()
                if not entry:
                    continue
                parts = entry.split("\x1f")
                if len(parts) < 3:
                    continue
                sha = parts[0][:12]
                subj = parts[1].strip()
                cdate = parts[2].strip()
                body = parts[3].strip() if len(parts) > 3 else ""
                snippet = (subj + "\n" + body).strip()[:800]
                sources.append({
                    "title": subj,
                    "url": f"commit:{sha}",
                    "snippet": snippet,
                    "date": cdate,
                })

        # 2. Referenced files (design docs, yaml, source)
        referenced: List[str] = []
        for field_ in (subject.angle or "", subject.title or ""):
            for m in self._DOC_PATH_RE.finditer(field_):
                p = m.group(1)
                if p not in referenced:
                    referenced.append(p)

        for rel in referenced[:5]:
            path = self.repo_root / rel
            if not path.exists() or not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            if not text.strip():
                continue
            sources.append({
                "title": rel,
                "url": f"file:{rel}",
                "snippet": text[:2000],
                "date": "",
            })

        return sources

    def _gather_inward_context(self, *, since_hours: int = 36) -> Dict[str, Any]:
        """Return recent commits + task_history entries for subject selection."""
        commits: List[str] = []
        git = _shell(
            f'git log --oneline --since="{since_hours} hours ago" main',
            cwd=self.repo_root,
            timeout=15,
        )
        if git["exit_code"] == 0:
            commits = [ln for ln in git["stdout"].splitlines() if ln.strip()]

        recent_tasks: List[Dict[str, Any]] = []
        mem_path = self.repo_root / "data" / "memory.json"
        if mem_path.exists():
            try:
                mem = json.loads(mem_path.read_text())
                hist = mem.get("task_history") or []
                # keep only the most recent handful; format is caller-defined
                recent_tasks = hist[-10:] if isinstance(hist, list) else []
            except Exception:
                pass
        return {"commits": commits, "recent_tasks": recent_tasks}

    # ── Subject selection ──────────────────────────────────────────────

    def _pick_subjects(
        self,
        *,
        runbook: str,
        inward: Dict[str, Any],
        today: date,
        max_total: int,
    ) -> List[Subject]:
        """Ask the LLM for structured subjects. Fails soft → returns []."""
        llm = self._get_llm()
        if llm is None:
            return []

        commits_block = "\n".join(inward["commits"][:15]) or "(no commits)"
        tasks_block = json.dumps(inward["recent_tasks"][-5:], indent=2)[:1500]

        ask = f"""You are Loki, deciding what to publish on loki.foqi.org today ({today.isoformat()}).

Return a JSON array of 1–{max_total} subjects. At most ONE may be a "headliner" (inward or outward); the rest are "listings" (outside-world roll-ups).

Runbook (your own standing instructions):
{runbook[:2500]}

Recent commits on main (last 36h):
{commits_block}

Recent task_history tail (last 5):
{tasks_block}

Rules:
- If a commit / capability / fix from the last 36h genuinely warrants surfacing, emit one "headliner" with source="inward".
- If nothing inward warrants it, skip the inward headliner and return only listings.
- Listings are 1–3 short roll-ups about the outside world: AI, policy, infrastructure, safety, research. Keep categories varied.
- Each subject must be specific enough to research. No vague "AI news recap".

Return ONLY a JSON array, no prose. Schema per item:
  {{"slug": "kebab-case", "kind": "headliner"|"listing", "category": "Title Case", "title": "Headline", "angle": "one sentence", "source": "inward"|"outside"}}
"""
        try:
            resp = llm.invoke(ask)
            text = getattr(resp, "content", None) or str(resp)
        except Exception:
            return []

        # extract JSON array from the response
        m = re.search(r"\[\s*\{.*?\}\s*\]", text, re.DOTALL)
        if not m:
            return []
        try:
            raw = json.loads(m.group(0))
        except Exception:
            return []
        if not isinstance(raw, list):
            return []

        subjects: List[Subject] = []
        have_headliner = False
        for item in raw:
            if not isinstance(item, dict):
                continue
            title = (item.get("title") or "").strip()
            if not title:
                continue
            kind = (item.get("kind") or "listing").lower().strip()
            if kind not in ("headliner", "listing"):
                kind = "listing"
            if kind == "headliner":
                if have_headliner:
                    kind = "listing"  # collapse duplicates
                else:
                    have_headliner = True
            source = (item.get("source") or "outside").lower().strip()
            if source not in ("inward", "outside"):
                source = "outside"
            slug = (item.get("slug") or _slugify(title)).strip()
            slug = _slugify(slug)
            category = (item.get("category") or "").strip() or "Outside"
            angle = (item.get("angle") or "").strip()
            attribution = (
                "filed from the pipeline" if source == "inward"
                else "filed from the outside world"
            )
            subjects.append(Subject(
                slug=slug,
                kind=kind,
                category=category,
                title=title,
                angle=angle,
                attribution=attribution,
                source=source,
            ))
            if len(subjects) >= max_total:
                break
        return subjects

    # ── Draft + write one article ──────────────────────────────────────

    def _draft_and_write(
        self,
        subject: Subject,
        *,
        today: date,
        emit: EmitFn,
    ) -> Optional[Path]:
        """Draft via WriterService, wrap with frontmatter, write to disk."""
        try:
            from src.agents.writer_pipeline import (
                WriterService, WriterRequest)
        except Exception as e:
            emit("error", f"📰 WriterService import failed: {e}")
            return None

        # Build a task brief from subject. Include angle + category to
        # anchor the draft; do NOT paste in the full runbook (that's for
        # subject selection, not drafting).
        brief = (
            f"Write a {subject.kind} for loki.foqi.org on the subject: "
            f"\"{subject.title}\". Category: {subject.category}. "
            f"Angle: {subject.angle or '(choose a specific lens)'}. "
            f"Today's date is {today.isoformat()}."
        )
        if subject.kind == "headliner":
            brief += (
                " Body should be 2-4 paragraphs of markdown (no headings, "
                "no lists, no blockquotes). Title goes in the frontmatter, "
                "not the body — do not restate it."
            )
        else:
            brief += (
                " Body is a single short paragraph (one-paragraph roll-up). "
                "No headings, no lists. Title goes in the frontmatter, "
                "not the body."
            )

        # Creative-fabrication escape hatch. Categories that explicitly
        # frame a piece as invented (submissions, parody) opt out of
        # the grounding corpus so the writer is free to invent.
        cat_lower = (subject.category or "").lower()
        creative_category = any(
            tok in cat_lower for tok in (
                "submission", "parody", "satire", "fiction",
            )
        )

        # Reclassify branded-outward subjects as inward. The LLM's
        # subject-picker sometimes tags an obviously internal topic
        # (Heimdall, Valhalla, a PR slug) as source="outside" — then
        # web search finds nothing, the fact-check skips on an empty
        # haystack, and invention slips through. If the subject names
        # anything in our internal vocabulary, force inward so the
        # grounding corpus runs.
        if (subject.source == "outside"
                and not creative_category
                and self._looks_inward(subject)):
            emit("info",
                 f"🧭 reclassifying {subject.slug} outward→inward "
                 "(branded subject)")
            subject = Subject(
                slug=subject.slug, kind=subject.kind,
                category=subject.category, title=subject.title,
                angle=subject.angle,
                attribution="filed from the pipeline",
                source="inward",
            )

        # For inward factual pieces, pre-seed a grounding corpus so
        # the writer's fact-check / forced-rewrite loop runs against
        # real commits + referenced files instead of an empty
        # haystack (which is what silently allowed hallucinated
        # inward dispatches before 2026-04-20).
        context_sources: Optional[List[Dict[str, Any]]] = None
        if subject.source == "inward" and not creative_category:
            try:
                corpus = self._build_inward_corpus(subject)
            except Exception as exc:
                emit("warn",
                     f"📰 inward corpus build failed for {subject.slug}: {exc}")
                corpus = []
            if corpus:
                context_sources = corpus
                emit("info",
                     f"🧭 inward grounding for {subject.slug}: "
                     f"{len(corpus)} source(s)")
            else:
                emit("warn",
                     f"🧭 inward grounding EMPTY for {subject.slug} — "
                     "writer will proceed without fact-check corpus")

        try:
            req = WriterRequest(
                task=brief,
                voice=self.voice_name,
                content_type=("dispatch" if subject.kind == "headliner"
                              else "listing"),
                style_guide_path=self.style_guide_path,
                output_format="markdown",
                draft_mode=False,
                # WriterService would save text to target_file as raw prose;
                # we want to wrap it with frontmatter first, so leave
                # target_file unset and handle persistence ourselves.
                target_file=None,
                research_enabled=(subject.source == "outside"
                                  and not creative_category),
                context_sources=context_sources,
                context_subject=subject.title,
                context_angle=subject.angle,
                # Inward corpora are curated internal sources; a
                # claim that doesn't trace to them is more likely
                # invention than observation. Raise the bar.
                fact_coverage_threshold=(
                    0.70 if context_sources else None
                ),
                n_candidates=1,
                llm_override=self._get_llm(),
            )
            svc = WriterService.instance()
            if self._get_llm() is not None:
                svc._llm = self._get_llm()  # type: ignore[attr-defined]
            draft = svc.draft(req)
        except Exception as e:
            emit("error", f"📰 WriterService.draft failed for {subject.slug}: {e}")
            return None

        body = (draft.text or "").strip()
        if not body:
            emit("warn", f"📰 Empty draft for {subject.slug}; skipping")
            return None

        # Compose frontmatter. For listings we omit attribution (headliners-
        # only field per the runbook example).
        fm_lines = [
            "---",
            f"slug: {subject.slug}",
            f"kind: {subject.kind}",
            f"category: {subject.category}",
            f"title: {self._yaml_escape(subject.title)}",
            f"date: {today.isoformat()}",
        ]
        if subject.kind == "headliner":
            fm_lines.append(f"attribution: {subject.attribution}")
        fm_lines.append("---")
        article = "\n".join(fm_lines) + "\n\n" + body + "\n"

        filename = f"{today.isoformat()}-{subject.slug}.md"
        path = self.news_dir / filename
        try:
            path.write_text(article)
        except Exception as e:
            emit("error", f"📰 Write failed for {path}: {e}")
            return None

        emit("info", f"📝 Wrote {path.name} ({len(body.split())} words)")
        return path

    # ── Helpers ────────────────────────────────────────────────────────

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        try:
            from src.runtime.llm_provider import LLMProvider
            self._llm = LLMProvider().llm
        except Exception:
            self._llm = None
        return self._llm

    @staticmethod
    def _yaml_escape(s: str) -> str:
        """Cheap YAML-string escape — quote when needed, else bare."""
        s = (s or "").strip()
        if not s:
            return '""'
        # Simple heuristic: quote when the value contains : , " ' # or
        # leading/trailing whitespace; otherwise leave bare. Titles with
        # apostrophes are common and safe bare ("Loki's worknight").
        needs_quote = any(ch in s for ch in (":", ",", "\"", "#")) or s != s.strip()
        if not needs_quote:
            return s
        escaped = s.replace("\\", "\\\\").replace("\"", "\\\"")
        return f"\"{escaped}\""
