"""API schemas."""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class RunRequest(BaseModel):
    task: str = Field(..., min_length=3, description="The task or question for the agent team")
    session_id: Optional[str] = Field(None, description="Session ID for memory continuity")

    model_config = {
        "json_schema_extra": {
            "example": {
                "task": "Research the latest advancements in multi-agent AI systems and write a summary report",
                "session_id": "user_abc123"
            }
        }
    }


class RunResponse(BaseModel):
    final_answer: str
    agent_history: List[str]
    research_output: Optional[str] = None
    code_output: Optional[str] = None
    review_output: Optional[str] = None
    analysis_output: Optional[str] = None
    error: Optional[str] = None
    iterations: int
    latency_seconds: float
    session_id: str
    model: str


class StreamEvent(BaseModel):
    node: str
    active_agent: Optional[str]
    is_complete: bool
    output_preview: str


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_provider: str
    model_name: str
    agents: List[str]
