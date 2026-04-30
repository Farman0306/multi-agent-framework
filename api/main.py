"""
FastAPI Application
Multi-Agent Framework REST API
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import json

from api.models.schemas import RunRequest, RunResponse, StreamEvent, HealthResponse
from src.orchestrator import MultiAgentOrchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

orchestrator: Optional[MultiAgentOrchestrator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the orchestrator on startup."""
    global orchestrator
    config_path = os.getenv("AGENT_CONFIG", "configs/config.yaml")
    try:
        orchestrator = MultiAgentOrchestrator.from_config(config_path)
        logger.info("MultiAgentOrchestrator loaded from config ✓")
    except Exception as e:
        logger.warning(f"Config load failed ({e}). Using defaults.")
        orchestrator = MultiAgentOrchestrator()
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Multi-Agent Framework API",
    description="A production-grade multi-agent system powered by LangGraph. Routes tasks to specialist AI agents: Researcher, Coder, Reviewer, Analyst, and Writer.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        llm_provider=orchestrator.llm_provider if orchestrator else "unknown",
        model_name=orchestrator.model_name if orchestrator else "unknown",
        agents=["supervisor", "researcher", "coder", "reviewer", "analyst", "writer"],
    )


@app.post("/run", response_model=RunResponse, tags=["Agent"])
async def run_task(request: RunRequest):
    """
    Run a task through the multi-agent pipeline.
    The Supervisor automatically routes to the right specialist agents.
    """
    if not orchestrator:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized.")
    try:
        result = orchestrator.run(
            task=request.task,
            session_id=request.session_id,
            return_full_state=False,
        )
        return RunResponse(**result)
    except Exception as e:
        logger.error(f"/run error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/run/stream", tags=["Agent"])
async def stream_task(request: RunRequest):
    """Stream agent execution events in real-time using Server-Sent Events."""
    if not orchestrator:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized.")

    def event_generator():
        try:
            for event in orchestrator.stream(task=request.task, session_id=request.session_id):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/graph/diagram", tags=["Utilities"])
async def get_diagram():
    """Return the Mermaid graph diagram of the agent pipeline."""
    if not orchestrator:
        raise HTTPException(status_code=503, detail="Orchestrator not initialized.")
    return {"diagram": orchestrator.get_graph_diagram()}
