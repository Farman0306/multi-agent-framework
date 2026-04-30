"""
Agent State Schema
Defines the shared typed state that flows through the LangGraph multi-agent graph.
"""

from typing import List, Optional, Dict, Any, Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    Shared state for the multi-agent graph.

    All agents read from and write to this state.
    Messages use the built-in LangGraph reducer (append-only).
    """

    # ── Conversation & Task ─────────────────────────────────────
    messages: Annotated[List[BaseMessage], operator.add]  # append-only message history
    task: str                          # Original user task / objective
    task_type: Optional[str]           # Classified task type (research / code / analysis)

    # ── Agent Routing ───────────────────────────────────────────
    next_agent: Optional[str]          # Which agent should run next
    active_agent: Optional[str]        # Currently executing agent name
    agent_history: List[str]           # Ordered list of agents that have run

    # ── Outputs ─────────────────────────────────────────────────
    research_output: Optional[str]     # Output from the Research Agent
    code_output: Optional[str]         # Output from the Coder Agent
    review_output: Optional[str]       # Output from the Code Reviewer Agent
    analysis_output: Optional[str]     # Output from the Data Analyst Agent
    final_answer: Optional[str]        # Synthesized final answer from Supervisor

    # ── Tool Execution ──────────────────────────────────────────
    tool_calls: List[Dict[str, Any]]   # Tool calls made so far
    tool_results: List[Dict[str, Any]] # Results from tool executions

    # ── Control Flow ────────────────────────────────────────────
    iteration: int                     # Graph iteration counter (prevents infinite loops)
    max_iterations: int                # Max allowed iterations
    error: Optional[str]               # Error message if any agent fails
    is_complete: bool                  # Whether the task is complete

    # ── Metadata ────────────────────────────────────────────────
    metadata: Dict[str, Any]           # Arbitrary metadata (timestamps, costs, etc.)
