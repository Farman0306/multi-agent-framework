"""
Multi-Agent LangGraph Builder
Constructs and compiles the full multi-agent StateGraph.

Graph topology:
                    ┌──────────────┐
              ┌────►│  researcher  │
              │     └──────┬───────┘
              │            │
  ┌────────┐  │     ┌──────▼───────┐
  │  START ├──┼────►│    coder     │
  └───┬────┘  │     └──────┬───────┘
      │        │            │
      ▼        │     ┌──────▼───────┐
  supervisor◄──┘     │   reviewer   │
      │              └──────┬───────┘
      │                     │
      │              ┌──────▼───────┐
      └─────────────►│   analyst    │
                     └──────┬───────┘
                            │
                     ┌──────▼───────┐
                     │    writer    │
                     └──────┬───────┘
                            │
                           END
"""

import logging
from typing import Literal, Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.graph.state import AgentState
from src.agents.supervisor import SupervisorAgent
from src.agents.researcher import ResearchAgent
from src.agents.coder import CoderAgent
from src.agents.reviewer import ReviewerAgent
from src.agents.analyst import AnalystAgent
from src.agents.writer import WriterAgent

logger = logging.getLogger(__name__)


def build_graph(
    llm_provider: str = "ollama",
    model_name: str = "llama3.2",
    supervisor_model: Optional[str] = None,
    use_memory: bool = True,
    max_iterations: int = 10,
) -> any:
    """
    Build and compile the multi-agent LangGraph.

    Args:
        llm_provider:    LLM provider for all agents ('openai', 'anthropic', 'ollama').
        model_name:      Default model for specialist agents.
        supervisor_model: Override model for the Supervisor (defaults to model_name).
        use_memory:      Enable conversation memory with MemorySaver checkpointer.
        max_iterations:  Max graph iterations before forcing completion.

    Returns:
        Compiled LangGraph CompiledGraph ready for invocation.
    """

    # ── Instantiate Agents ────────────────────────────────────
    supervisor = SupervisorAgent(
        llm_provider=llm_provider,
        model_name=supervisor_model or model_name,
    )
    researcher = ResearchAgent(llm_provider=llm_provider, model_name=model_name)
    coder = CoderAgent(llm_provider=llm_provider, model_name=model_name)
    reviewer = ReviewerAgent(llm_provider=llm_provider, model_name=model_name)
    analyst = AnalystAgent(llm_provider=llm_provider, model_name=model_name)
    writer = WriterAgent(llm_provider=llm_provider, model_name=model_name)

    # ── Build Graph ───────────────────────────────────────────
    graph = StateGraph(AgentState)

    # Register all nodes
    graph.add_node("supervisor", supervisor)
    graph.add_node("researcher", researcher)
    graph.add_node("coder", coder)
    graph.add_node("reviewer", reviewer)
    graph.add_node("analyst", analyst)
    graph.add_node("writer", writer)

    # Entry point — always start at supervisor
    graph.set_entry_point("supervisor")

    # Supervisor routes to specialist agents based on next_agent
    graph.add_conditional_edges(
        "supervisor",
        _route_from_supervisor,
        {
            "researcher": "researcher",
            "coder": "coder",
            "reviewer": "reviewer",
            "analyst": "analyst",
            "writer": "writer",
            "end": END,
        },
    )

    # All specialist agents report back to supervisor after completing
    for agent_name in ["researcher", "coder", "reviewer", "analyst", "writer"]:
        graph.add_conditional_edges(
            agent_name,
            _route_after_specialist,
            {
                "supervisor": "supervisor",
                "end": END,
            },
        )

    # ── Compile ───────────────────────────────────────────────
    checkpointer = MemorySaver() if use_memory else None
    compiled = graph.compile(checkpointer=checkpointer)

    logger.info(
        f"Multi-agent graph compiled | provider={llm_provider} | model={model_name} | memory={use_memory}"
    )
    return compiled


# ── Routing Functions ─────────────────────────────────────────

def _route_from_supervisor(
    state: AgentState,
) -> Literal["researcher", "coder", "reviewer", "analyst", "writer", "end"]:
    """Decide which node to go to after the supervisor runs."""
    next_agent = state.get("next_agent", "FINISH")
    is_complete = state.get("is_complete", False)
    error = state.get("error")

    if is_complete or next_agent == "FINISH" or error:
        return "end"

    valid = {"researcher", "coder", "reviewer", "analyst", "writer"}
    if next_agent in valid:
        logger.debug(f"[router] supervisor → {next_agent}")
        return next_agent

    logger.warning(f"[router] Unknown next_agent='{next_agent}', routing to end")
    return "end"


def _route_after_specialist(state: AgentState) -> Literal["supervisor", "end"]:
    """After any specialist agent, return to supervisor unless done."""
    if state.get("is_complete") or state.get("error"):
        return "end"
    return "supervisor"
