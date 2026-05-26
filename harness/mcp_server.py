from fastapi import FastAPI, HTTPException, Depends, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import os
import sys
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mcp_server")

app = FastAPI(title='Foci MCP Harness Server (Secure Public)', version='0.2.5')

# Security: API Key (set via env)
API_KEY = os.getenv('API_KEY', 'dev-only-insecure-key')
ALLOWED_ORIGINS = os.getenv('ALLOWED_ORIGINS', 'http://localhost:3000,http://localhost:8000').split(',')

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=['GET', 'POST'],
    allow_headers=['*'],
)

# Lazy import for Loki to avoid import errors at startup
_loki = None
def get_loki():
    global _loki
    if _loki is None:
        try:
            from src.foci.loki import Loki
            _loki = Loki()
        except ImportError:
            logger.warning("Loki not available - authenticated endpoints will be stubbed")
            _loki = None
    return _loki

async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail='Invalid or missing API key')
    return True

class GoalCreate(BaseModel):
    description: str
    success_criteria: List[str]
    version: str = 'v1.0'

class SwarmSpawn(BaseModel):
    goal_id: str
    num_agents: int = 3
    focus: str = 'task'

@app.get('/health')
def health_check():
    return {'status': 'healthy', 'service': 'foci-mcp-harness', 'secure': True, 'version': '0.2.5'}

# Public manifest endpoint for Grok custom connector installation
# Support both GET and POST (Grok sends POST first during install)
@app.api_route('/', methods=['GET', 'POST'])
@app.api_route('/manifest', methods=['GET', 'POST'])
async def connector_manifest(request: Request):
    logger.info(f"GROK CONNECTOR REQUEST to {request.url.path} ({request.method})")
    logger.info(f"Headers: {dict(request.headers)}")
    try:
        body = await request.json()
        logger.info(f"Body: {body}")
    except:
        logger.info("Body: (no JSON body or empty)")
    manifest = {
        "name": "Foci MCP Harness",
        "version": "0.2.5",
        "description": "MCP server exposing Foci agent library, goal orchestration, and Git collaboration workflows for Grok/Loki testing.",
        "endpoints": {
            "health": "/health",
            "goals": "/goals (requires X-API-Key)",
            "swarms": "/swarms (requires X-API-Key)",
            "metrics": "/metrics/{goal_id} (requires X-API-Key)",
            "git_pr": "/git/pr (requires X-API-Key)"
        },
        "auth": "X-API-Key header required for all functional endpoints except /health and /manifest",
        "docs": "/docs",
        "openapi_url": "/openapi.json"
    }
    logger.info(f"Returning manifest: {manifest}")
    return manifest

@app.post('/goals', dependencies=[Depends(verify_api_key)])
def create_goal(g: GoalCreate):
    loki = get_loki()
    if loki is None:
        return {"error": "Loki not available in this environment"}
    goal = loki.create_goal(g.description, g.success_criteria, g.version)
    return goal.to_dict()

@app.post('/swarms', dependencies=[Depends(verify_api_key)])
def spawn_swarm(s: SwarmSpawn):
    loki = get_loki()
    if loki is None:
        return {"error": "Loki not available in this environment"}
    try:
        swarm = loki.spawn_swarm(s.goal_id, s.num_agents, s.focus)
        return {'swarm_id': swarm.id, 'num_agents': len(swarm.agents), 'status': swarm.status}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get('/metrics/{goal_id}', dependencies=[Depends(verify_api_key)])
def get_metrics(goal_id: str):
    loki = get_loki()
    if loki is None:
        return {"error": "Loki not available in this environment"}
    try:
        return loki.measure_progress(goal_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post('/git/pr', dependencies=[Depends(verify_api_key)])
def create_pr(goal_id: str, branch: str = 'feature/test'):
    loki = get_loki()
    if loki is None:
        return {"error": "Loki not available in this environment"}
    pr = loki.simulate_git_pr(goal_id, branch)
    if 'error' in pr:
        raise HTTPException(status_code=404, detail=pr['error'])
    return pr

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host=os.getenv('HOST', '0.0.0.0'), port=int(os.getenv('PORT', 8000)))
