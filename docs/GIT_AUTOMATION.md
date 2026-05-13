# Git Hook Automation, CI Integration & Merge Conflict Resolution

**Status:** Exploration phase (new branch from main)

This document outlines plans to extend the local git connector and `git_expert` with:

- Git hook automation
- CI pipeline integration
- Enhanced merge conflict resolution

## 1. Git Hook Automation

### Goals
- Pre-commit: Run secret scan + style checks using `git_connector.pre_commit_secret_scan()`
- Pre-push: Run tests + lint before pushing
- Post-merge: Trigger `git_expert` review or notification

### Proposed Implementation
```bash
# .git/hooks/pre-commit (example)
#!/bin/sh
python -m tools.git_connector pre_commit_secret_scan .
if [ $? -ne 0 ]; then
  echo "Secrets detected — aborting commit"
  exit 1
fi
```

**Next:** Add a `install_hooks()` helper in `git_connector.py`.

## 2. CI Pipeline Integration

### Goals
- GitHub Actions workflow that uses the local git connector for:
  - Stale branch cleanup
  - Merge readiness checks
  - Automated conflict detection

### Proposed Workflow (`.github/workflows/git-automation.yml`)
```yaml
name: Git Automation
on: [push, pull_request]
jobs:
  git-checks:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Run git_expert checks
        run: |
          python -m tools.git_connector classify_status .
          python -m tools.git_connector list_stale_branches . --days 14
```

**Next:** Create reusable composite action.

## 3. Merge Conflict Resolution

### Current State
`git_expert.yaml` already has `conflict_resolver_system` prompt and `recover_flow`.

### Proposed Enhancements
- Integrate `git_connector` methods (`find_lost_commits`, `reflog`) directly into conflict resolution flow.
- Add `resolve_conflict()` method that calls the LLM resolver and optionally applies the merged content (with safety gate).

### Next Steps
1. Add `resolve_conflict(file_path, content)` to `git_connector.py`
2. Wire it into `git_expert` recipes
3. Add unit tests

## Paper Trail
- New branch: `feat/git-hooks-ci-conflict-resolution` (from latest main)
- This doc added as starting point for exploration.

**Ready for implementation.** Please confirm which area to prioritize first (hooks / CI / conflict resolution).