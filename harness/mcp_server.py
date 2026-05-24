import os
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from foci.loki import Loki

app = FastAPI(
    title="Foci MCP Harness",
    description="Model Context Protocol (MCP) server for Grok",
    version="0.2.0"
)

API_KEY = os.getenv("API_KEY", "dev-only-insecure-key")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "https://grok.x.ai").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    openapi_schema["servers"] = [{"url": "https://handpick-favoring-confess.ngrok-free.dev"}]
    openapi_schema.setdefault("components", {}).setdefault("securitySchemes", {})["APIKeyHeader"] = {
        "type": "apiKey", "in": "header", "name": "X-API-Key"
    }
    openapi_schema["security"] = [{"APIKeyHeader": []}]
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid X-API-Key")
    return True

class GoalCreate(BaseModel):
    description: str
    success_criteria: List[str]
    version: str = "v1.0"

class SwarmSpawn(BaseModel):
    goal_id: str
    num_agents: int = 3
    focus: str = "task"

@app.get("/")
async def root():
    return {"service": "Foci MCP Harness", "protocol": "MCP", "status": "ready"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "protocol": "Model Context Protocol (MCP)"}

@app.post("/openapi.json")
async def openapi_post():
    return app.openapi()

@app.post("/goals", dependencies=[Depends(verify_api_key)])
async def create_goal(g: GoalCreate):
    loki = Loki()
    goal = loki.create_goal(g.description, g.success_criteria, g.version)
    return goal.to_dict()

@app.post("/swarms", dependencies=[Depends(verify_api_key)])
async def spawn_swarm(s: SwarmSpawn):
    loki = Loki()
    try:
        swarm = loki.spawn_swarm(s.goal_id, s.num_agents, s.focus)
        return {"swarm_id": swarm.id, "num_agents": len(swarm.agents), "status": swarm.status}
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/metrics/{goal_id}", dependencies=[Depends(verify_api_key)])
async def get_metrics(goal_id: str):
    loki = Loki()
    try:
        return loki.measure_progress(goal_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/git/pr", dependencies=[Depends(verify_api_key)])
async def create_pr(goal_id: str, branch: str = "feature/test"):
    loki = Loki()
    pr = loki.simulate_git_pr(goal_id, branch)
    if "error" in pr:
        raise HTTPException(status_code=404, detail=pr["error"])
    return pr

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
