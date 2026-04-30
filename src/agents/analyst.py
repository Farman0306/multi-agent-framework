"""
Data Analyst Agent
Analyzes data, performs statistical reasoning, and interprets results.
"""

import logging
from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.graph.state import AgentState

logger = logging.getLogger(__name__)

ANALYST_SYSTEM_PROMPT = """You are an expert Data Analyst Agent. Your capabilities:

1. Analyze datasets, statistics, and numerical data
2. Interpret charts, graphs, and visualizations
3. Perform statistical reasoning (mean, median, distributions, correlations)
4. Write Python code for data analysis using pandas, numpy, matplotlib
5. Identify trends, outliers, and actionable insights
6. Explain findings in plain language for non-technical audiences

Always:
- Provide both the analysis code AND the interpretation
- Highlight the most important insights first
- Include caveats about data limitations
"""


class AnalystAgent(BaseAgent):
    """
    Analyst Agent — performs data analysis and statistical reasoning.

    Returns analysis in `analysis_output`.
    """

    def __init__(self, llm_provider: str = "ollama", model_name: str = "llama3.2", **kwargs):
        super().__init__(
            name="analyst",
            role="data analyst",
            system_prompt=ANALYST_SYSTEM_PROMPT,
            llm_provider=llm_provider,
            model_name=model_name,
            temperature=0.2,
            **kwargs,
        )

    def run(self, state: AgentState) -> Dict[str, Any]:
        task = state["task"]
        research = state.get("research_output", "")
        code = state.get("code_output", "")

        context_parts = []
        if research:
            context_parts.append(f"Research context:\n{research}")
        if code:
            context_parts.append(f"Existing code:\n{code}")

        context = "\n\n".join(context_parts) if context_parts else None

        messages = self._build_messages(
            f"Perform data analysis for the following task:\n\n{task}",
            extra_context=context,
        )
        analysis = self._invoke(messages)

        from langchain_core.messages import AIMessage
        return {
            "analysis_output": analysis,
            "messages": [AIMessage(content=analysis, name=self.name)],
        }
