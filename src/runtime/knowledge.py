# src/runtime/knowledge.py
"""Domain knowledge loader — scans config/knowledge/*.yaml and returns
rules matching the user's query. Used by coder and tester agents."""
import re
from pathlib import Path
from typing import Optional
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


def splice_step_output(existing_code: str, snippet: str, filename: str,
                       diff_hint: str = None) -> str:
    """Splice a code snippet into an existing file.

    diff_hint controls splice strategy:
      "js"    — insert before last </script>
      "html"  — insert before first <script>
      "mixed" — split HTML elements before <script>, JS before </script>
      None    — auto-detect via regex (fallback)

    Non-HTML files: append to end.
    """
    is_html = filename.endswith((".html", ".htm"))
    if not is_html:
        return existing_code.rstrip() + "\n\n" + snippet.strip() + "\n"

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


def apply_tester_checks(content: str, query: str) -> list[str]:
    """Run knowledge-driven tester checks against file content.
    Returns list of issue strings (empty = all passed)."""
    issues = []
    query_lower = query.lower()
    for check in get_tester_checks(query):
        pattern = check.get("pattern", "")
        error = check.get("error", "Knowledge check failed.")

        # Skip checks that only apply when query has specific keywords
        only_when = check.get("only_when_query_has", [])
        if only_when and not any(kw in query_lower for kw in only_when):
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
