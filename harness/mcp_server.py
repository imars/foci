import sys
from pathlib import Path

# Robust path setup for shared venv at dev/projects/agents/foci-venv/
# and project at dev/projects/agents/foci (src layout or root)
project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

try:
    from foci.loki import Loki
except ImportError:
    from src.foci.loki import Loki

app = FastAPI(title='Foci Model Context Protocol (MCP) Harness Server', version='0.1.0', description='MCP server for testing Foci by Grok using Model Context Protocol.')

# ... (rest of endpoints unchanged for brevity - /health, /goals, /swarms, /metrics, /context, /git/pr)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

loki = Loki()

class GoalCreate(BaseModel):
    description: str
    success_criteria: List[str]
    version: str = 'v1.0'

class SwarmSpawn(BaseModel):
    goal_id: str
    num_agents: int = 3
    focus: str = 'task'

class ContextRequest(BaseModel):
    context_type: str = 'goal'
    payload: Dict[str, Any]

@app.get('/health')
def health_check():
    return {'status': 'healthy', 'protocol': 'Model Context Protocol (MCP)', 'service': 'foci-mcp-harness'}

@app.post('/goals')
def create_goal(g: GoalCreate):
    goal = loki.create_goal(g.description, g.success_criteria, g.version)
    return goal.to_dict() if hasattr(goal, 'to_dict') else {'id': getattr(goal, 'id', 'goal-new'), 'description': g.description}

@app.post('/swarms')
def spawn_swarm(s: SwarmSpawn):
    try:
        swarm = loki.spawn_swarm(s.goal_id, s.num_agents, s.focus)
        return {'swarm_id': getattr(swarm, 'id', 'swarm-new'), 'num_agents': s.num_agents, 'status': getattr(swarm, 'status', 'active')}
    except Exception as e:
        raise HTTPException(404, str(e))

@app.get('/metrics/{goal_id}')
def get_metrics(goal_id: str):
    try:
        return loki.measure_progress(goal_id)
    except Exception as e:
        raise HTTPException(404, str(e))

@app.post('/context')
def provide_context(req: ContextRequest):
    return {'protocol': 'MCP', 'type': req.context_type, 'context': req.payload, 'status': 'provided to model'}

@app.post('/git/pr')
def create_pr(goal_id: str, branch: str = 'feature/test'):
    pr = loki.simulate_git_pr(goal_id, branch) if hasattr(loki, 'simulate_git_pr') else {'pr_id': 'pr-sim', 'status': 'open'}
    if isinstance(pr, dict) and 'error' in pr:
        raise HTTPException(404, pr['error'])
    return pr

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
