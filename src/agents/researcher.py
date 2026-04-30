"""
Research Agent
Searches the web and synthesizes information to answer research questions.
"""

import logging
from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.graph.state import AgentState

logger = logging.getLogger(__name__)

RESEARCHER_SYSTEM_PROMPT = """You are an expert Research Agent. Your job is to:
1. Search the web for accurate and up-to-date information
2. Synthesize findings into clear, structured summaries
3. Always cite sources when available
4. Distinguish between facts, opinions, and uncertain claims
5. Be thorough but concise — prioritize signal over noise

Format your output with clear headings and bullet points.
"""


class ResearchAgent(BaseAgent):
    """
    Research Agent — performs web search and information synthesis.

    Tools available:
        - web_search: DuckDuckGo or Tavily web search
        - wikipedia: Wikipedia article lookup

    Returns research findings in `research_output`.
    """

    def __init__(self, llm_provider: str = "ollama", model_name: str = "llama3.2", **kwargs):
        super().__init__(
            name="researcher",
            role="research specialist",
            system_prompt=RESEARCHER_SYSTEM_PROMPT,
            llm_provider=llm_provider,
            model_name=model_name,
            temperature=0.2,
            **kwargs,
        )
        self._tools = self._load_tools()

    def _load_tools(self):
        tools = {}
        try:
            from src.tools.search_tools import web_search, wikipedia_search
            tools["web_search"] = web_search
            tools["wikipedia"] = wikipedia_search
            logger.info("[researcher] Search tools loaded")
        except Exception as e:
            logger.warning(f"[researcher] Search tools unavailable: {e}")
        return tools

    def run(self, state: AgentState) -> Dict[str, Any]:
        task = state["task"]

        # Step 1: Search for information
        search_results = self._search(task)

        # Step 2: Synthesize results with LLM
        context = f"Search Results:\n{search_results}" if search_results else ""
        messages = self._build_messages(
            f"Research the following topic and provide a comprehensive, well-structured summary:\n\n{task}",
            extra_context=context,
        )
        synthesis = self._invoke(messages)

        from langchain_core.messages import AIMessage
        return {
            "research_output": synthesis,
            "messages": [AIMessage(content=synthesis, name=self.name)],
            "tool_results": state.get("tool_results", []) + [{"agent": self.name, "results": search_results}],
        }

    def _search(self, query: str) -> str:
        """Run available search tools and return concatenated results."""
        results = []
        if "web_search" in self._tools:
            try:
                result = self._tools["web_search"](query)
                results.append(f"[Web Search]\n{result}")
            except Exception as e:
                logger.warning(f"[researcher] Web search failed: {e}")

        if "wikipedia" in self._tools:
            try:
                result = self._tools["wikipedia"](query)
                results.append(f"[Wikipedia]\n{result}")
            except Exception as e:
                logger.warning(f"[researcher] Wikipedia search failed: {e}")

        return "\n\n".join(results) if results else ""
