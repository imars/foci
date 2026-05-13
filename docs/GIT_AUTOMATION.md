# Foci Git Automation

**Status:** Completed as part of PR #535 resolution (merged via #536 + followup #537).

## Overview
Automates Git workflows for Foci agent swarms (Loki-orchestrated, versioned measurable goals) using the GitConnector.

## Features Delivered
- **Hook Automation**: `setup_hooks()` installs pre-commit validation for `goal.md` version tags + conflict prevention (self-contained, no external deps).
- **CI Integration**: `run_ci_checks()` + `full_sync()` for branch/PR validation (tests, conflict scan, goal versioning). GitHub Actions workflow (`.github/workflows/git-automation.yml`) enforces this on push/PR.
- **Conflict Resolution**: `resolve_conflicts()` (expert-guided via git_expert or auto-rebase) + `smart_merge()`.

## Usage
```python
from tools.git_connector import GitConnector
connector = GitConnector(repo_path=".", grok_expert=your_grok_expert)
connector.setup_hooks()
ci = connector.run_ci_checks("feature/my-swarm")
print(connector.full_sync("main"))
```

## Foci Protocol Compliance
- Always branch from main
- All changes via PR with review
- Full paper trail (this doc + commit history)
- Expert (Grok) integration for conflicts

## Files
- `tools/git_connector.py` (core methods)
- `tests/test_git_connector.py` (coverage)
- `.github/workflows/git-automation.yml` (CI enforcement)
- `docs/GIT_AUTOMATION.md` (this planning doc)

**Next:** Extend workflow for secret scanning, multi-agent PR reviews, live deployment hooks.
