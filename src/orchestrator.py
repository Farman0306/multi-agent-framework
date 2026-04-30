"""
Multi-Agent Framework — Main Orchestrator
High-level interface for running the multi-agent LangGraph pipeline.
"""

import logging
import time
import uuid
from typing import Dict, Any, Optional, Iterator

from src.graph.builder import build_graph
from src.graph.state import AgentState
from src.memory.conversation_memory import ConversationMemory
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)


class MultiAgentOrchestrator:
    """
    High-level interface for the multi-agent LangGraph pipeline.

    Usage:
        orchestrator = MultiAgentOrchestrator.from_config("configs/config.yaml")
        result = orchestrator.run("Research the latest trends in LLM agents")
        print(result["final_answer"])
    """

    def __init__(
        self,
        llm_provider: str = "ollama",
        model_name: str = "llama3.2",
        supervisor_model: Optional[str] = None,
        use_memory: bool = True,
        max_iterations: int = 10,
    ):
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.max_iterations = max_iterations
        self._graph = build_graph(
            llm_provider=llm_provider,
            model_name=model_name,
            supervisor_model=supervisor_model,
            use_memory=use_memory,
            max_iterations=max_iterations,
        )
        logger.info("MultiAgentOrchestrator initialized ✓")

    def run(
        self,
        task: str,
        session_id: Optional[str] = None,
        return_full_state: bool = False,
    ) -> Dict[str, Any]:
        """
        Run the multi-agent pipeline on a task.

        Args:
            task:             The user task or question.
            session_id:       Session ID for memory checkpointing (auto-generated if not set).
            return_full_state: Return the full AgentState instead of a summary.

        Returns:
            Dict with final_answer, agent_history, latency, and metadata.
        """
        start = time.time()
        session_id = session_id or str(uuid.uuid4())

        initial_state: AgentState = {
            "messages": [HumanMessage(content=task)],
            "task": task,
            "task_type": None,
            "next_agent": None,
            "active_agent": None,
            "agent_history": [],
            "research_output": None,
            "code_output": None,
            "review_output": None,
            "analysis_output": None,
            "final_answer": None,
            "tool_calls": [],
            "tool_results": [],
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "error": None,
            "is_complete": False,
            "metadata": {"session_id": session_id, "started_at": start},
        }

        config = {"configurable": {"thread_id": session_id}}
        final_state: AgentState = self._graph.invoke(initial_state, config=config)

        elapsed = round(time.time() - start, 3)

        if return_full_state:
            return dict(final_state)

        return {
            "final_answer": final_state.get("final_answer") or final_state.get("research_output") or "No answer generated.",
            "agent_history": final_state.get("agent_history", []),
            "research_output": final_state.get("research_output"),
            "code_output": final_state.get("code_output"),
            "review_output": final_state.get("review_output"),
            "analysis_output": final_state.get("analysis_output"),
            "error": final_state.get("error"),
            "iterations": final_state.get("iteration", 0),
            "latency_seconds": elapsed,
            "session_id": session_id,
            "model": f"{self.llm_provider}/{self.model_name}",
        }

    def stream(self, task: str, session_id: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        """
        Stream agent execution events as they happen.

        Yields one event dict per agent node execution.
        """
        session_id = session_id or str(uuid.uuid4())

        initial_state: AgentState = {
            "messages": [HumanMessage(content=task)],
            "task": task,
            "task_type": None,
            "next_agent": None,
            "active_agent": None,
            "agent_history": [],
            "research_output": None,
            "code_output": None,
            "review_output": None,
            "analysis_output": None,
            "final_answer": None,
            "tool_calls": [],
            "tool_results": [],
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "error": None,
            "is_complete": False,
            "metadata": {"session_id": session_id},
        }

        config = {"configurable": {"thread_id": session_id}}
        for event in self._graph.stream(initial_state, config=config):
            for node_name, node_state in event.items():
                yield {
                    "node": node_name,
                    "active_agent": node_state.get("active_agent"),
                    "is_complete": node_state.get("is_complete", False),
                    "output_preview": self._preview(node_state),
                }

    def get_graph_diagram(self) -> str:
        """Return Mermaid diagram of the agent graph."""
        try:
            return self._graph.get_graph().draw_mermaid()
        except Exception:
            return "Diagram unavailable. Install: pip install grandalf"

    def _preview(self, state: Dict) -> str:
        for key in ["final_answer", "research_output", "code_output", "review_output", "analysis_output"]:
            val = state.get(key)
            if val:
                return val[:200] + "..." if len(val) > 200 else val
        return ""

    @classmethod
    def from_config(cls, config_path: str) -> "MultiAgentOrchestrator":
        """Load orchestrator from a YAML config file."""
        import yaml
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        agent_cfg = cfg.get("agents", {})
        return cls(
            llm_provider=agent_cfg.get("llm_provider", "ollama"),
            model_name=agent_cfg.get("model_name", "llama3.2"),
            supervisor_model=agent_cfg.get("supervisor_model"),
            use_memory=agent_cfg.get("use_memory", True),
            max_iterations=agent_cfg.get("max_iterations", 10),
        )
