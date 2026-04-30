"""
Writer Agent
Writes reports, summaries, documentation, and structured content.
"""

import logging
from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.graph.state import AgentState

logger = logging.getLogger(__name__)

WRITER_SYSTEM_PROMPT = """You are a professional Technical Writer Agent. Your skills:

1. Write clear, well-structured reports and documentation
2. Summarize complex technical topics for different audiences
3. Create README files, API docs, and user guides
4. Draft blog posts, articles, and executive summaries
5. Synthesize outputs from multiple sources into a cohesive narrative

Writing principles:
- Lead with the most important information
- Use clear headings and bullet points
- Avoid jargon unless writing for technical audiences
- Always include a TL;DR / executive summary at the top
"""


class WriterAgent(BaseAgent):
    """
    Writer Agent — creates reports, documentation, and written summaries.

    Synthesizes all previous agent outputs into polished written content.
    Returns result in `final_answer`.
    """

    def __init__(self, llm_provider: str = "ollama", model_name: str = "llama3.2", **kwargs):
        super().__init__(
            name="writer",
            role="technical writer",
            system_prompt=WRITER_SYSTEM_PROMPT,
            llm_provider=llm_provider,
            model_name=model_name,
            temperature=0.4,   # Slightly higher for more natural writing
            **kwargs,
        )

    def run(self, state: AgentState) -> Dict[str, Any]:
        task = state["task"]

        # Gather all previous outputs
        context_parts = []
        if state.get("research_output"):
            context_parts.append(f"## Research Findings\n{state['research_output']}")
        if state.get("code_output"):
            context_parts.append(f"## Code Solution\n{state['code_output']}")
        if state.get("review_output"):
            context_parts.append(f"## Code Review\n{state['review_output']}")
        if state.get("analysis_output"):
            context_parts.append(f"## Data Analysis\n{state['analysis_output']}")

        context = "\n\n---\n\n".join(context_parts) if context_parts else ""

        messages = self._build_messages(
            f"Write a comprehensive, well-structured response for:\n\n{task}",
            extra_context=context if context else None,
        )
        written_output = self._invoke(messages)

        from langchain_core.messages import AIMessage
        return {
            "final_answer": written_output,
            "messages": [AIMessage(content=written_output, name=self.name)],
            "is_complete": True,
        }
