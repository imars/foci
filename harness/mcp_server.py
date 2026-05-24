import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root / "src"))

try:
    from foci.loki import Loki
    loki = Loki()
    USING_REAL_LOKI = True
except ImportError:
    # Mock for testing the MCP harness when foci package not in venv
    class MockLoki:
        def create_goal(self, description, success_criteria, version="v1.0"):
            return type('obj', (object,), {'id': 'goal-mock', 'to_dict': lambda s: {'id': 'goal-mock', 'description': description, 'progress': 0.0}})()
        def spawn_swarm(self, goal_id, num_agents=3, focus='task'):
            return type('obj', (object,), {'id': 'swarm-mock', 'status': 'active'})()
        def measure_progress(self, goal_id):
            return {'goal': {'id': goal_id, 'progress': 0.5}, 'swarm_metrics': None}
        def simulate_git_pr(self, goal_id, branch):
            return {'pr_id': 'pr-mock', 'status': 'open'}
    loki = MockLoki()
    USING_REAL_LOKI = False

app = FastAPI(title='Foci Model Context Protocol (MCP) Harness Server', version='0.1.0', description='MCP server for testing Foci by Grok (Model Context Protocol). Works with or without full Foci package.')

# ... rest of code (endpoints unchanged)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any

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
    return {'status': 'healthy', 'protocol': 'Model Context Protocol (MCP)', 'using_real_loki': USING_REAL_LOKI}

@app.post('/goals')
def create_goal(g: GoalCreate):
    goal = loki.create_goal(g.description, g.success_criteria, g.version)
    return goal.to_dict() if hasattr(goal, 'to_dict') else {'id': 'goal-mock', 'description': g.description}

@app.post('/swarms')
def spawn_swarm(s: SwarmSpawn):
    try:
        swarm = loki.spawn_swarm(s.goal_id, s.num_agents, s.focus)
        return {'swarm_id': getattr(swarm, 'id', 'swarm-mock'), 'num_agents': s.num_agents, 'status': getattr(swarm, 'status', 'active')}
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
    pr = loki.simulate_git_pr(goal_id, branch)
    return pr

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
