"""Shared inward-grounding corpus builder.

Gathers the same git-log + referenced-file shape that
`PublisherAgent._build_inward_corpus` produces, but as a standalone
callable so the writer pipeline (reached via `loki_prompt` planner
routing, not via the publisher) can auto-ground factual drafts that
name internal topics.

Sources emitted match the writer's web-research shape — each dict has
`title`, `url`, `snippet`, `date` — so the existing
`_render_sources_block` / `_coverage` / `_fact_rewrite` loop runs
identically regardless of origin.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional


_DOC_PATH_RE = re.compile(
    r"(?:(?<=[\s\"'(])|^)"
    r"((?:docs|loki-site|src)/[A-Za-z0-9_./\-]+?\.(?:md|yaml|py))"
    r"(?=[\s\"'.,;:)]|$)"
)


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


def has_inward_vocabulary(text: str) -> bool:
    return bool(_INWARD_VOCAB_RE.search(text or ""))


def has_referenced_paths(text: str) -> bool:
    return bool(_DOC_PATH_RE.search(text or ""))


def _parse_git_log(stdout: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for entry in stdout.split("\x1e"):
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
        out.append({
            "title": subj,
            "url": f"commit:{sha}",
            "snippet": snippet,
            "date": cdate,
        })
    return out


def _collect_referenced_files(
    repo_root: Path, scan_texts: Iterable[str], *, limit: int = 5,
) -> List[Dict[str, Any]]:
    referenced: List[str] = []
    for text in scan_texts:
        for m in _DOC_PATH_RE.finditer(text or ""):
            p = m.group(1)
            if p not in referenced:
                referenced.append(p)

    sources: List[Dict[str, Any]] = []
    for rel in referenced[:limit]:
        path = Path(repo_root) / rel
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


def build_inward_corpus(
    repo_root: Path,
    *,
    scan_texts: Iterable[str] = (),
    since_hours: int = 36,
    shell: Optional[Callable[..., Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Assemble grounding sources for an inward draft.

    Parameters:
        repo_root: repo to `git log` against.
        scan_texts: free-form strings scanned for docs/src/loki-site
            paths — each referenced file is loaded as a source.
        since_hours: commit lookback window.
        shell: optional `_shell`-shaped callable (dict with
            exit_code / stdout / stderr). Defaults to
            `publisher._shell` so existing monkey-patches keep working.
    """
    if shell is None:
        # Late import so tests that patch `src.agents.publisher._shell`
        # still see their patch — resolving through the publisher
        # module here hits the patched attribute.
        from src.agents import publisher as _pub
        shell = _pub._shell

    sources: List[Dict[str, Any]] = []

    git = shell(
        f'git log --since="{since_hours} hours ago" main '
        "--format=%H%x1f%s%x1f%cs%x1f%b%x1e",
        cwd=repo_root,
        timeout=20,
    )
    if git.get("exit_code") == 0 and (git.get("stdout") or "").strip():
        sources.extend(_parse_git_log(git["stdout"]))

    sources.extend(
        _collect_referenced_files(repo_root, scan_texts)
    )
    return sources
