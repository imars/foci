# Installing GrokConnector in Grok

## Quick Install
```bash
git clone https://github.com/imars/foci.git
cd foci
pip install -e .
```

## Usage inside Grok
```python
from tools.grok_connector import GrokConnector

gc = GrokConnector(repo_path=".")
print(gc.create_goal_branch("feature/new-swarm"))
print(gc.full_safety_sync())
```

## Features Available to Grok
- All GitConnector methods + safety (secret scan, dynamic risk scoring, expert guidance)
- Goal-branch creation
- Pre-merge safety checks

## Skill Registration (for Grok tool system)
- Name: `foci_git_connector`
- Description: Full Git operations + safety for Foci agent swarms

Now fully installed and ready for Loki-orchestrated swarms.
