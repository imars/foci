# Promotion: output-file-exists

- Candidate id: `output-file-exists`
- Kind: `coder_negative_example`
- Source report: `out/miner/reports/2026-04-20-01-34.md`
- Source sessions: `m0-m3-v2-2026-04-19`, `m0-m3-v3-2026-04-19`, `[unkn:2888b3c223b7]`, `m3-1-verify-1776641857`
- Observed in: 4 sessions
- Promoted at: `2026-04-20T05:22:26+00:00`
- Already present before this run: `False`

## Rule landed

> If the task requires a named output file (e.g. display-tex.html), you MUST emit that exact filename. The tester cannot infer or rename files.

## Miner note

Coder generates code referencing an output file but fails to emit the file itself. Tester phrases as 'Output file X does not exist. Coder must create it.'

## Baseline metric (pre-promotion)

- Metric id: `output_file_exists`
- `window`: `7d`
- `sessions_total`: `18`
- `sessions_with_regression`: `4`
- `regression_rate`: `0.2222`
- `project_filter`: `None`
- `log_files_scanned`: `['/Users/ian/dev/projects/agents/foci/data/observations/2026-04/events.jsonl', '/Users/ian/dev/projects/agents/foci/Claude/.claude/worktrees/unruffled-franklin-e0284b/data/observations/2026-04/events.jsonl', '/Users/ian/dev/projects/agents/foci/Claude/.claude/worktrees/modest-tesla-90f932/data/observations/2026-04/events.jsonl', '/Users/ian/dev/projects/agents/foci/Claude/.claude/worktrees/romantic-hodgkin-7a2ae4/data/observations/2026-04/events.jsonl', '/Users/ian/dev/projects/agents/foci/Claude/.claude/worktrees/nervous-gagarin-289319/data/observations/2026-04/events.jsonl', '/Users/ian/dev/projects/agents/foci/.claude/worktrees/m3-sub-project-routing/data/observations/2026-04/events.jsonl']`

Follow-up: after N natural L2 runs land in the observation log, re-run the metric query and report whether the rate dropped. No triggered benchmark in M2 — measurement is via future natural runs.

