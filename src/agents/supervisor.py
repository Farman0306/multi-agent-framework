"""
Supervisor Agent
The orchestrator that classifies tasks and routes them to the right specialist agents.
"""

import logging
import json
from typing import Dict, Any, List

from langchain_core.messages import AIMessage
from src.agents.base_agent import BaseAgent
from src.graph.state import AgentState

logger = logging.getLogger(__name__)

SUPERVISOR_SYSTEM_PROMPT = """You are a Supervisor AI agent responsible for orchestrating a team of specialist agents.

Your team consists of:
- **researcher**:  Web search, fact-finding, summarizing information from the internet
- **coder**:       Writing, debugging, and explaining Python/JavaScript/SQL code
- **reviewer**:    Code review, security analysis, best practices feedback
- **analyst**:     Data analysis, statistics, chart interpretation, CSV/JSON insights
- **writer**:      Writing reports, summaries, documentation, and structured content

Your responsibilities:
1. Analyze the user's task carefully
2. Decide which agent(s) should handle it and in what order
3. After each agent completes, decide what to do next: route to another agent or finalize
4. When the task is fully resolved, respond with FINISH

Always respond in valid JSON format:
{
  "reasoning": "brief explanation of your decision",
  "next": "agent_name OR FINISH",
  "instruction": "specific instruction for the next agent"
}
"""


class SupervisorAgent(BaseAgent):
    """
    Supervisor Agent — routes tasks to specialist agents.

    Decision logic:
        - Classifies the incoming task
        - Routes to the appropriate specialist
        - After each specialist runs, re-evaluates and routes again or finalizes
    """

    VALID_AGENTS = {"researcher", "coder", "reviewer", "analyst", "writer", "FINISH"}

    def __init__(self, llm_provider: str = "ollama", model_name: str = "llama3.2", **kwargs):
        super().__init__(
            name="supervisor",
            role="orchestrator",
            system_prompt=SUPERVISOR_SYSTEM_PROMPT,
            llm_provider=llm_provider,
            model_name=model_name,
            temperature=0.1,   # Low temp for consistent routing decisions
            **kwargs,
        )

    def run(self, state: AgentState) -> Dict[str, Any]:
        task = state["task"]
        agent_history = state.get("agent_history", [])
        iteration = state.get("iteration", 0)
        max_iter = state.get("max_iterations", 10)

        # Guard: force finish if max iterations hit
        if iteration >= max_iter:
            logger.warning(f"[supervisor] Max iterations ({max_iter}) reached. Forcing FINISH.")
            return self._finish(state, reason="max_iterations_reached")

        # Build context from previous agent outputs
        context = self._build_context(state)

        prompt = f"""Task: {task}

Agents already executed: {agent_history}
Current iteration: {iteration}/{max_iter}

{context}

Based on the above, what should happen next? Respond in JSON."""

        messages = self._build_messages(prompt)
        raw = self._invoke(messages)

        decision = self._parse_decision(raw)
        next_agent = decision.get("next", "FINISH")
        instruction = decision.get("instruction", task)
        reasoning = decision.get("reasoning", "")

        logger.info(f"[supervisor] Routing → {next_agent} | reason: {reasoning}")

        if next_agent == "FINISH":
            return self._finish(state, reasoning)

        if next_agent not in self.VALID_AGENTS:
            logger.warning(f"[supervisor] Unknown agent '{next_agent}', defaulting to FINISH")
            return self._finish(state, f"Unknown agent: {next_agent}")

        return {
            "next_agent": next_agent,
            "task": instruction,            # Pass refined instruction to next agent
            "iteration": iteration + 1,
            "is_complete": False,
        }

    def _build_context(self, state: AgentState) -> str:
        parts = []
        if state.get("research_output"):
            parts.append(f"Research Output:\n{state['research_output']}")
        if state.get("code_output"):
            parts.append(f"Code Output:\n{state['code_output']}")
        if state.get("review_output"):
            parts.append(f"Review Output:\n{state['review_output']}")
        if state.get("analysis_output"):
            parts.append(f"Analysis Output:\n{state['analysis_output']}")
        return "\n\n".join(parts) if parts else "No outputs yet."

    def _parse_decision(self, raw: str) -> Dict[str, str]:
        """Parse JSON decision from LLM response."""
        try:
            # Strip markdown code fences if present
            clean = raw.strip().strip("```json").strip("```").strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            logger.warning(f"[supervisor] Could not parse JSON: {raw[:200]}")
            # Fallback: look for agent name in text
            for agent in self.VALID_AGENTS:
                if agent.lower() in raw.lower():
                    return {"next": agent, "instruction": raw, "reasoning": "text fallback"}
            return {"next": "FINISH", "instruction": raw, "reasoning": "parse failed"}

    def _finish(self, state: AgentState, reason: str = "") -> Dict[str, Any]:
        """Synthesize all agent outputs into a final answer."""
        parts = []
        if state.get("research_output"):
            parts.append(f"## Research\n{state['research_output']}")
        if state.get("code_output"):
            parts.append(f"## Code\n{state['code_output']}")
        if state.get("review_output"):
            parts.append(f"## Code Review\n{state['review_output']}")
        if state.get("analysis_output"):
            parts.append(f"## Analysis\n{state['analysis_output']}")

        final_answer = "\n\n".join(parts) if parts else "Task completed."
        logger.info(f"[supervisor] FINISH — {reason}")
        return {
            "next_agent": "FINISH",
            "final_answer": final_answer,
            "is_complete": True,
        }
