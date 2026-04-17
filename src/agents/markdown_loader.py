"""Markdown agent loader (focus_022).

Parses .md files under config/agents/ with YAML frontmatter into
MarkdownAgent instances. A MarkdownAgent is a thin shim that
implements the minimum agent protocol: it has a name, description,
and an `invoke(prompt, llm=None)` method that calls the LLM with a
pre-rendered system prompt + user prompt.

Frontmatter schema (all optional except name; unknown keys preserved
as metadata):

    ---
    name: summariser
    description: Produces 3-bullet summaries of research reports.
    model_hint: claude-sonnet-4-20250514
    skills: [file_skill, db_skill]
    tags: [utility, summarisation]
    ---

    # Body is the system prompt. Markdown formatting preserved.

A single broken file never prevents other agents from loading — each
file is parsed in isolation and failures log a WARN.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class MarkdownAgent:
    name: str
    description: str = ""
    model_hint: str = ""
    skills: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    system_prompt: str = ""
    source_path: str = ""

    def invoke(self, user_prompt: str, llm=None) -> str:
        """Run the agent's LLM with the pre-rendered system prompt.

        Returns the LLM response's .content (string). Callers that want
        raw response objects should use .invoke_raw. When no LLM is
        supplied and no global provider is reachable, returns an empty
        string — MarkdownAgent is a thin shim, not a fallback strategy.
        """
        resp = self.invoke_raw(user_prompt, llm=llm)
        if resp is None:
            return ""
        return getattr(resp, "content", None) or str(resp)

    def invoke_raw(self, user_prompt: str, llm=None):
        """Like invoke() but returns the raw provider response object."""
        prompt = f"{self.system_prompt}\n\nUser: {user_prompt}" if self.system_prompt else user_prompt
        target = llm
        if target is None:
            try:
                from src.runtime.llm_provider import LLMProvider
                target = LLMProvider().llm
            except Exception:
                return None
        try:
            return target.invoke(prompt)
        except Exception:
            return None

    def describe(self) -> str:
        """Return a compact one-liner for agent listings."""
        bits = [self.name]
        if self.description:
            bits.append(self.description)
        if self.model_hint:
            bits.append(f"model={self.model_hint}")
        return " · ".join(bits)


def parse_markdown_agent(text: str, source: str = "") -> Optional[MarkdownAgent]:
    """Parse the contents of a single .md file into a MarkdownAgent.

    Returns None (with a WARN logged) when the file lacks a valid
    frontmatter block or the required `name` field.
    """
    frontmatter, body = _split_frontmatter(text)
    if frontmatter is None:
        print(f"⚠️ [markdown_loader] {source}: missing frontmatter block; skipping")
        return None
    try:
        fm = yaml.safe_load(frontmatter) or {}
    except Exception as exc:
        print(f"⚠️ [markdown_loader] {source}: invalid YAML frontmatter: {exc}")
        return None
    if not isinstance(fm, dict):
        print(f"⚠️ [markdown_loader] {source}: frontmatter must be a mapping; skipping")
        return None
    name = str(fm.get("name") or "").strip()
    if not name:
        print(f"⚠️ [markdown_loader] {source}: missing required 'name'; skipping")
        return None
    return MarkdownAgent(
        name=name,
        description=str(fm.get("description") or ""),
        model_hint=str(fm.get("model_hint") or ""),
        skills=list(fm.get("skills") or []),
        tags=list(fm.get("tags") or []),
        system_prompt=body.strip(),
        source_path=str(source),
    )


def _split_frontmatter(text: str):
    """Split `---\\n…\\n---\\n<body>` into (frontmatter_yaml, body).

    Returns (None, text) when no frontmatter block is present.
    """
    if not text.lstrip().startswith("---"):
        return None, text
    # Strip up to and including the first '---' line.
    stripped = text.lstrip()
    lines = stripped.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text
    try:
        end = next(i for i, l in enumerate(lines[1:], start=1)
                   if l.strip() == "---")
    except StopIteration:
        return None, text
    frontmatter = "\n".join(lines[1:end])
    body = "\n".join(lines[end + 1:])
    return frontmatter, body


def load_markdown_agents(
    directory: str | Path = "config/agents",
) -> List[MarkdownAgent]:
    """Load every .md file under `directory` into a MarkdownAgent.

    Missing directory is a silent no-op (returns []). Per-file failures
    are logged and skipped — one broken file never blocks the others.
    """
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        return []
    agents: List[MarkdownAgent] = []
    for md in sorted(dir_path.glob("*.md")):
        try:
            text = md.read_text(encoding="utf-8")
        except Exception as exc:
            print(f"⚠️ [markdown_loader] {md}: unreadable: {exc}")
            continue
        agent = parse_markdown_agent(text, source=str(md))
        if agent is not None:
            agents.append(agent)
    return agents


def register_markdown_agents(
    registry,
    directory: str | Path = "config/agents",
) -> Dict[str, str]:
    """Load + register markdown agents into a registry.

    Deduplicates against the registry's existing entries — a pre-
    registered Python agent with the same name WINS and the markdown
    version is skipped with a WARN. Returns a {name: status} dict
    describing what landed.
    """
    results: Dict[str, str] = {}
    existing = _existing_agent_names(registry)
    for agent in load_markdown_agents(directory):
        if agent.name in existing:
            print(f"⚠️ [markdown_loader] '{agent.name}' already registered "
                  f"(python agent wins; markdown version ignored)")
            results[agent.name] = "skipped_duplicate"
            continue
        try:
            register_fn = getattr(registry, "register_agent", None) or \
                          getattr(registry, "register", None)
            if register_fn is None:
                results[agent.name] = "no_register_method"
                continue
            register_fn(agent.name, agent)
            results[agent.name] = "registered"
        except Exception as exc:
            print(f"⚠️ [markdown_loader] failed to register '{agent.name}': {exc}")
            results[agent.name] = f"error:{type(exc).__name__}"
    return results


def _existing_agent_names(registry) -> set:
    """Best-effort: try common accessor patterns to read registered names."""
    try:
        internal = getattr(registry, "_agents", None)
        if isinstance(internal, dict):
            return set(internal.keys())
    except Exception:
        pass
    return set()
