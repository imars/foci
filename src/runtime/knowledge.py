# src/runtime/knowledge.py
"""Domain knowledge loader — scans config/knowledge/*.yaml and returns
rules matching the user's query. Used by coder and tester agents.

focus_013 inc.2 adds a pure-read validator (`validate_knowledge_files`)
used by the Architect to fail loud early on stale knowledge references.
The splice engine below (splice_step_output) is load-bearing for small-
model diff-based coding and is NOT modified by the validator.
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import yaml

_KNOWLEDGE_DIR = Path("config/knowledge")
_cache: Optional[list[dict]] = None


def _load_all() -> list[dict]:
    """Load and cache all domain knowledge YAML files."""
    global _cache
    if _cache is not None:
        return _cache
    _cache = []
    if not _KNOWLEDGE_DIR.exists():
        return _cache
    for f in sorted(_KNOWLEDGE_DIR.glob("*.yaml")):
        try:
            with open(f, encoding="utf-8") as fh:
                domain = yaml.safe_load(fh)
            if domain and "detect_keywords" in domain:
                _cache.append(domain)
        except Exception as e:
            print(f"[knowledge] Failed to load {f.name}: {e}")
    return _cache


def match_domains(query: str) -> list[dict]:
    """Return all domains whose detect_keywords match the query.
    Supports 'excludes_domains' — if domain A lists domain B in its excludes,
    and both match, domain B is dropped. This lets LaTeX suppress PDF rules."""
    query_lower = query.lower()
    matched = [d for d in _load_all()
               if any(kw in query_lower for kw in d.get("detect_keywords", []))]
    # Collect excluded domain names
    excluded = set()
    for d in matched:
        excluded.update(d.get("excludes_domains", []))
    if excluded:
        matched = [d for d in matched if d.get("name") not in excluded]
    return matched


def get_model_hint(query: str) -> str | None:
    """Return model_hint from the first matching domain, or None."""
    for domain in match_domains(query):
        hint = domain.get("model_hint")
        if hint:
            return hint
    return None


def get_coder_rules(query: str) -> str:
    """Return coder rules for all matching domains, joined as numbered list."""
    rules = []
    for domain in match_domains(query):
        rules.extend(domain.get("coder_rules", []))
    if not rules:
        return ""
    lines = [f"  {i+1}. {r}" for i, r in enumerate(rules)]
    return "DOMAIN-SPECIFIC RULES (from knowledge base):\n" + "\n".join(lines)


def get_environment_rules(query: str) -> str:
    """Combine domain knowledge with actual environment state.

    If the query matches a domain (e.g. 'pdf'), return which libraries from
    that domain are actually installed so the coder picks the right one.
    """
    matched = match_domains(query)
    if not matched:
        return ""
    try:
        from src.skills.dependency_skill import get_dependency_skill, PACKAGE_CATEGORIES
        cats = get_dependency_skill().list_installed()
    except Exception:
        return ""

    lines = []
    for domain in matched:
        domain_name = domain.get("name", "unknown")
        # Find which category matches this domain
        for cat, pkgs in cats.items():
            if cat == "_all":
                continue
            if cat in domain_name.lower() or domain_name.lower() in cat:
                lines.append(f"Installed {cat} libraries: {', '.join(pkgs)}")
    if lines:
        return "ENVIRONMENT (use these — already installed):\n  " + "\n  ".join(lines)
    return ""


def get_tester_checks(query: str) -> list[dict]:
    """Return tester checks for all matching domains."""
    checks = []
    for domain in match_domains(query):
        checks.extend(domain.get("tester_checks", []))
    return checks


def get_build_steps(query: str) -> list[dict]:
    """Return build_steps for matching domains/tasks. Empty list = use one-shot."""
    query_lower = query.lower()
    for domain in match_domains(query):
        steps_by_task = domain.get("build_steps", {})
        for task_key, steps in steps_by_task.items():
            if task_key in query_lower:
                print(f"📋 [Knowledge] Found {len(steps)} build steps for '{task_key}' domain")
                return steps
    return []


def validate_step_test(content: str, test_string: str) -> list[str]:
    """Validate file content against a step's test string.
    Test string is comma-separated list of required patterns/keywords."""
    issues = []
    for pattern in test_string.split(","):
        pattern = pattern.strip()
        if not pattern:
            continue
        if pattern not in content:
            issues.append(f"Missing: {pattern}")
    return issues


def apply_template_step(step: dict) -> str:
    """For skip_llm steps, apply the template directly. Returns the content."""
    template = step.get("template", "")
    return template.replace("{CODE}", "").strip() + "\n"


_DEDUPE_TAGS = ("form", "style")


def _dedupe_wholesale_blocks(existing_code: str, snippet: str) -> str:
    """Strip a top-level <form>/<style> block from existing_code when the
    snippet contains a replacement for it.

    Small-model diff-mode output often rebuilds a whole <form>...</form>
    or <style>...</style> block as part of a "fix". The default splice
    is additive, so that snippet piles a second form/style onto the
    file → tester keeps failing → loop. This helper removes the
    existing block so the splice lands cleanly.

    Conservative: only acts when BOTH the existing file and the snippet
    contain EXACTLY ONE matching block. Files with legitimately
    multiple forms/styles are untouched.
    """
    result = existing_code
    for tag in _DEDUPE_TAGS:
        pat = re.compile(rf"<{tag}\b[^>]*>[\s\S]*?</{tag}>", re.IGNORECASE)
        existing_matches = pat.findall(result)
        snippet_matches = pat.findall(snippet)
        if len(existing_matches) == 1 and len(snippet_matches) == 1:
            result = pat.sub("", result, count=1)
    return result


def splice_step_output(existing_code: str, snippet: str, filename: str,
                       diff_hint: str = None) -> str:
    """Splice a code snippet into an existing file.

    diff_hint controls splice strategy:
      "js"    — insert before last </script>
      "html"  — insert before first <script>
      "mixed" — split HTML elements before <script>, JS before </script>
      None    — auto-detect via regex (fallback)

    Non-HTML files: append to end.

    For HTML files: if the snippet contains a full <form> or <style>
    block and the existing file has exactly one matching block, the
    existing one is removed first so the splice replaces instead of
    duplicating. Other tags (<script>, <div>, etc.) are left alone —
    they legitimately appear multiple times.
    """
    is_html = filename.endswith((".html", ".htm"))
    if not is_html:
        return existing_code.rstrip() + "\n\n" + snippet.strip() + "\n"

    # Pre-pass: dedupe wholesale <form>/<style> replacements so they
    # don't stack on repeated tester-feedback cycles.
    existing_code = _dedupe_wholesale_blocks(existing_code, snippet)

    if diff_hint == "js" or (diff_hint is None and not _has_html_elements(snippet)):
        # JS snippet — insert before last </script>
        last_close = existing_code.rfind("</script>")
        if last_close != -1:
            return existing_code[:last_close] + "\n" + snippet.strip() + "\n" + existing_code[last_close:]
        return existing_code.rstrip() + "\n" + snippet.strip() + "\n"

    if diff_hint == "html":
        # Pure HTML — insert before first <script
        first_script = existing_code.find("<script")
        if first_script != -1:
            return existing_code[:first_script] + snippet.strip() + "\n" + existing_code[first_script:]
        body_close = existing_code.rfind("</body>")
        if body_close != -1:
            return existing_code[:body_close] + snippet.strip() + "\n" + existing_code[body_close:]
        return existing_code.rstrip() + "\n" + snippet.strip() + "\n"

    # Mixed: split HTML elements before <script>, JS before </script>
    html_parts = re.findall(
        r'(<(?:div|button|span|p|h[1-6]|style)[\s\S]*?</(?:div|button|span|p|h[1-6]|style)>)',
        snippet, re.DOTALL)
    js_parts = re.findall(
        r'(function\s+\w+[\s\S]*?)(?=function\s+\w+|\Z)', snippet)

    result = existing_code
    if html_parts:
        first_script = result.find("<script")
        if first_script != -1:
            result = result[:first_script] + "\n".join(html_parts) + "\n" + result[first_script:]
    if js_parts:
        last_close = result.rfind("</script>")
        if last_close != -1:
            result = result[:last_close] + "\n".join(js_parts) + "\n" + result[last_close:]
    if not html_parts and not js_parts:
        last_close = result.rfind("</script>")
        if last_close != -1:
            result = result[:last_close] + snippet.strip() + "\n" + result[last_close:]
    return result


def _has_html_elements(snippet: str) -> bool:
    return bool(re.search(r'<(div|button|span|p|h[1-6]|input|form|ul|ol)', snippet))


# ---------------------------------------------------------------------------
# Knowledge writing — enables Loki's learner agent to persist new domains
# ---------------------------------------------------------------------------

_DRAFTS_DIR = _KNOWLEDGE_DIR / "_drafts"

_MAX_CODER_RULES = 20
_MAX_TESTER_CHECKS = 15


def invalidate_cache() -> None:
    """Force reload of knowledge domains on next query."""
    global _cache
    _cache = None


def validate_domain_schema(domain: dict) -> list[str]:
    """Return list of validation errors (empty = valid).

    Checks:
    - name: required str
    - detect_keywords: required non-empty list[str]
    - coder_rules: optional list[str], max 20
    - tester_checks: optional list[dict] with valid regex patterns, max 15
    - build_steps: optional dict[str, list[dict]]
    """
    errors = []

    # name
    name = domain.get("name")
    if not name or not isinstance(name, str):
        errors.append("'name' is required and must be a non-empty string")

    # detect_keywords
    keywords = domain.get("detect_keywords")
    if not keywords or not isinstance(keywords, list) or len(keywords) == 0:
        errors.append("'detect_keywords' is required and must be a non-empty list")
    elif not all(isinstance(k, str) for k in keywords):
        errors.append("'detect_keywords' must contain only strings")

    # coder_rules
    rules = domain.get("coder_rules", [])
    if rules:
        if not isinstance(rules, list):
            errors.append("'coder_rules' must be a list of strings")
        elif len(rules) > _MAX_CODER_RULES:
            errors.append(f"'coder_rules' exceeds max {_MAX_CODER_RULES} (got {len(rules)})")
        elif not all(isinstance(r, str) for r in rules):
            errors.append("'coder_rules' must contain only strings")

    # tester_checks
    checks = domain.get("tester_checks", [])
    if checks:
        if not isinstance(checks, list):
            errors.append("'tester_checks' must be a list of dicts")
        elif len(checks) > _MAX_TESTER_CHECKS:
            errors.append(f"'tester_checks' exceeds max {_MAX_TESTER_CHECKS} (got {len(checks)})")
        else:
            for i, check in enumerate(checks):
                if not isinstance(check, dict):
                    errors.append(f"tester_checks[{i}]: must be a dict")
                    continue
                # pattern — required, must be valid regex
                pattern = check.get("pattern")
                if not pattern or not isinstance(pattern, str):
                    errors.append(f"tester_checks[{i}]: 'pattern' is required")
                else:
                    try:
                        re.compile(pattern)
                    except re.error as e:
                        errors.append(f"tester_checks[{i}]: invalid regex '{pattern}': {e}")
                # error message — required
                if not check.get("error") or not isinstance(check.get("error"), str):
                    errors.append(f"tester_checks[{i}]: 'error' message is required")
                # exactly one of must_exist / must_not_exist
                has_exist = check.get("must_exist") is True
                has_not_exist = check.get("must_not_exist") is True
                if not has_exist and not has_not_exist:
                    errors.append(f"tester_checks[{i}]: must have 'must_exist' or 'must_not_exist' set to true")
                elif has_exist and has_not_exist:
                    errors.append(f"tester_checks[{i}]: cannot have both 'must_exist' and 'must_not_exist'")

    # build_steps
    steps = domain.get("build_steps")
    if steps is not None:
        if not isinstance(steps, dict):
            errors.append("'build_steps' must be a dict mapping task_key to list of step dicts")
        else:
            for key, step_list in steps.items():
                if not isinstance(step_list, list):
                    errors.append(f"build_steps['{key}']: must be a list")
                    continue
                for j, step in enumerate(step_list):
                    if not isinstance(step, dict):
                        errors.append(f"build_steps['{key}'][{j}]: must be a dict")
                    elif not step.get("step") or not step.get("test"):
                        errors.append(f"build_steps['{key}'][{j}]: 'step' and 'test' are required")

    return errors


def write_domain(domain: dict, draft: bool = True) -> Path:
    """Validate and write a domain YAML. Returns path written.

    draft=True  → writes to config/knowledge/_drafts/{name}.yaml (invisible to _load_all)
    draft=False → writes to config/knowledge/{name}.yaml (production)

    Raises ValueError if validation fails.
    """
    errors = validate_domain_schema(domain)
    if errors:
        raise ValueError(f"Domain validation failed: {'; '.join(errors)}")

    name = domain["name"]
    if draft:
        target_dir = _DRAFTS_DIR
    else:
        target_dir = _KNOWLEDGE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    path = target_dir / f"{name}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(domain, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    invalidate_cache()
    label = "draft" if draft else "production"
    print(f"📝 [Knowledge] Wrote {label} domain '{name}' → {path}")
    return path


def list_existing_keywords() -> dict[str, list[str]]:
    """Return {domain_name: [keywords]} for all loaded domains."""
    result = {}
    for domain in _load_all():
        name = domain.get("name", "unknown")
        result[name] = domain.get("detect_keywords", [])
    return result


def promote_draft(domain_name: str) -> Path:
    """Move a draft domain to production. Returns new path.
    Raises FileNotFoundError if draft doesn't exist."""
    draft_path = _DRAFTS_DIR / f"{domain_name}.yaml"
    if not draft_path.exists():
        raise FileNotFoundError(f"No draft found: {draft_path}")

    prod_path = _KNOWLEDGE_DIR / f"{domain_name}.yaml"
    import shutil
    shutil.move(str(draft_path), str(prod_path))

    invalidate_cache()
    print(f"✅ [Knowledge] Promoted draft '{domain_name}' → {prod_path}")
    return prod_path


def apply_tester_checks(content: str, query: str,
                        filename: str | None = None) -> list[str]:
    """Run knowledge-driven tester checks against file content.
    Returns list of issue strings (empty = all passed).

    When `filename` is provided, checks may be scoped to specific file
    extensions via the optional `only_when_ext` field (list of lowercase
    extensions including the dot, e.g. [".tex"]). This prevents a
    LaTeX-domain check like `\\documentclass must exist` from firing on
    an HTML file whose JS strings happen to contain backslash-commands
    such as \\frac or \\sum (MathJax input).
    """
    issues = []
    query_lower = query.lower()
    file_ext = Path(filename).suffix.lower() if filename else None
    for check in get_tester_checks(query):
        pattern = check.get("pattern", "")
        error = check.get("error", "Knowledge check failed.")

        # Skip checks that only apply when query has specific keywords
        only_when = check.get("only_when_query_has", [])
        if only_when and not any(kw in query_lower for kw in only_when):
            continue

        # Skip checks scoped to file extensions the current file isn't.
        # If the filename isn't known, fall back to content-sniff
        # (i.e. run the check).
        only_when_ext = check.get("only_when_ext", [])
        if only_when_ext and file_ext is not None:
            allowed = {e.lower() for e in only_when_ext}
            if file_ext not in allowed:
                continue

        found = bool(re.search(pattern, content))

        if check.get("must_not_exist") and found:
            # Check for exclusion pattern (e.g. "OrbitControls.js" is OK)
            exclude = check.get("exclude_pattern")
            if exclude and exclude in content:
                continue
            # Check for "unless_also_has" — if any of these exist, skip the issue
            unless = check.get("unless_also_has", [])
            if unless and any(u in content for u in unless):
                continue
            issues.append(error)

        elif check.get("must_exist") and not found:
            issues.append(error)

    return issues


# =====================================================================
# Knowledge-YAML validator (focus_013 increment 2)
# Pure read. Does not touch the splice engine above or any runtime cache.
# =====================================================================

_ALLOWED_DIFF_HINTS = ("js", "html", "mixed")


@dataclass
class KnowledgeWarning:
    file: str              # relative path (e.g. config/knowledge/threejs.yaml)
    line: int              # 1-based; 1 when the precise line can't be inferred
    field: str             # dotted path into the YAML doc
    message: str           # human-readable problem description

    def format(self) -> str:
        return f"{self.file}:{self.line}  [{self.field}] {self.message}"


def _line_of_key(text: str, key: str, occurrence: int = 1) -> int:
    """Return the 1-based line where `key:` appears for the Nth occurrence.
    Falls back to 1 if not found."""
    hit = 0
    for i, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.lstrip()
        if stripped.startswith(f"{key}:") or stripped.startswith(f"- {key}:"):
            hit += 1
            if hit == occurrence:
                return i
    return 1


def _model_priority_names() -> set:
    """Collect known model names from config/model_priority.yaml, if present.

    Returned set is empty on any failure — the validator treats this as
    'can't cross-check' rather than flagging false stale-refs.
    """
    path = Path("config/model_priority.yaml")
    if not path.exists():
        return set()
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except Exception:
        return set()
    names: set = set()

    def _walk(obj):
        if isinstance(obj, str):
            # Model names are the leaf strings; collect them all.
            names.add(obj)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)

    _walk(data)
    return names


def validate_knowledge_files(
    knowledge_dir: Path | str | None = None,
    *,
    cross_check_models: bool = True,
) -> List[KnowledgeWarning]:
    """Validate every knowledge YAML under `knowledge_dir`.

    Checks performed (pure-read, no side effects):
      - YAML parses without syntax error.
      - Top-level keys present: `name`, `detect_keywords` non-empty.
      - `detect_keywords` is a list of strings.
      - `build_steps` (if present) is a dict keyed by family; each value is
        a list of step dicts; each step has non-empty `step` and `test`.
      - `diff_hint` (if present) is one of {js, html, mixed}.
      - `model_hint` (if present, and cross_check_models=True) references
        a known model name in config/model_priority.yaml.

    Returns a list of KnowledgeWarning — empty means all good.
    """
    root = Path(knowledge_dir) if knowledge_dir else _KNOWLEDGE_DIR
    warnings: List[KnowledgeWarning] = []
    if not root.exists():
        return warnings

    known_models = _model_priority_names() if cross_check_models else set()

    for yaml_path in sorted(root.glob("*.yaml")):
        # Skip _drafts or any hidden sub-dir content; top level only.
        if yaml_path.parent.name == "_drafts":
            continue
        rel = str(yaml_path)
        text = ""
        try:
            text = yaml_path.read_text(encoding="utf-8")
        except Exception as exc:
            warnings.append(KnowledgeWarning(
                file=rel, line=1, field="<file>",
                message=f"unreadable: {exc}"))
            continue

        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            line = 1
            mark = getattr(exc, "problem_mark", None)
            if mark is not None:
                line = mark.line + 1
            warnings.append(KnowledgeWarning(
                file=rel, line=line, field="<parse>",
                message=f"yaml parse error: {exc}"))
            continue

        if not isinstance(data, dict):
            warnings.append(KnowledgeWarning(
                file=rel, line=1, field="<root>",
                message="top-level YAML must be a mapping"))
            continue

        # --- required top-level keys ---
        if "name" not in data or not str(data.get("name") or "").strip():
            warnings.append(KnowledgeWarning(
                file=rel, line=_line_of_key(text, "name"),
                field="name", message="missing or empty"))

        kws = data.get("detect_keywords")
        if not isinstance(kws, list) or not kws:
            warnings.append(KnowledgeWarning(
                file=rel, line=_line_of_key(text, "detect_keywords"),
                field="detect_keywords",
                message="must be a non-empty list of strings"))
        else:
            for i, kw in enumerate(kws):
                if not isinstance(kw, str) or not kw.strip():
                    warnings.append(KnowledgeWarning(
                        file=rel,
                        line=_line_of_key(text, "detect_keywords"),
                        field=f"detect_keywords[{i}]",
                        message="entry must be a non-empty string"))

        # --- build_steps structural checks ---
        build_steps = data.get("build_steps")
        if build_steps is not None:
            if not isinstance(build_steps, dict):
                warnings.append(KnowledgeWarning(
                    file=rel, line=_line_of_key(text, "build_steps"),
                    field="build_steps",
                    message="must be a mapping of family → list"))
            else:
                step_occ = 0
                for family, steps in build_steps.items():
                    if not isinstance(steps, list):
                        warnings.append(KnowledgeWarning(
                            file=rel, line=_line_of_key(text, family),
                            field=f"build_steps.{family}",
                            message="must be a list of step dicts"))
                        continue
                    for idx, step in enumerate(steps):
                        step_occ += 1
                        step_line = _line_of_key(text, "step", step_occ)
                        if not isinstance(step, dict):
                            warnings.append(KnowledgeWarning(
                                file=rel, line=step_line,
                                field=f"build_steps.{family}[{idx}]",
                                message="step must be a mapping"))
                            continue
                        if not str(step.get("step") or "").strip():
                            warnings.append(KnowledgeWarning(
                                file=rel, line=step_line,
                                field=f"build_steps.{family}[{idx}].step",
                                message="empty or missing"))
                        if not str(step.get("test") or "").strip():
                            warnings.append(KnowledgeWarning(
                                file=rel, line=step_line,
                                field=f"build_steps.{family}[{idx}].test",
                                message="empty or missing"))
                        dh = step.get("diff_hint")
                        if dh is not None and dh not in _ALLOWED_DIFF_HINTS:
                            warnings.append(KnowledgeWarning(
                                file=rel, line=step_line,
                                field=f"build_steps.{family}[{idx}].diff_hint",
                                message=(
                                    f"unknown diff_hint {dh!r}; expected one "
                                    f"of {list(_ALLOWED_DIFF_HINTS)}"
                                )))

        # --- model_hint cross-check ---
        # Sentinels like '__cerebras__' are routing hints, not literal model
        # names — skip cross-check for those so the validator doesn't flag
        # existing, intentional usages as stale.
        model_hint = data.get("model_hint")
        if (isinstance(model_hint, str)
                and not (model_hint.startswith("__") and model_hint.endswith("__"))
                and cross_check_models and known_models
                and model_hint not in known_models):
            warnings.append(KnowledgeWarning(
                file=rel, line=_line_of_key(text, "model_hint"),
                field="model_hint",
                message=(
                    f"model {model_hint!r} not found in "
                    f"config/model_priority.yaml"
                )))

    return warnings


def format_knowledge_warnings(warnings: List[KnowledgeWarning]) -> str:
    """Render warnings for inclusion in an architect response / log line."""
    if not warnings:
        return ""
    header = f"Knowledge YAML warnings ({len(warnings)}):"
    body = "\n".join(f"  - {w.format()}" for w in warnings)
    return header + "\n" + body
