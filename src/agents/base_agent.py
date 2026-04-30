"""
Base Agent
Abstract base class for all agents in the framework.
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from src.graph.state import AgentState

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for all specialized agents.

    Every agent:
        - Has a name, role, and system prompt
        - Receives the full AgentState
        - Returns a partial state update
        - Logs execution time and errors

    Subclass and implement `run()` to create a new agent.
    """

    def __init__(
        self,
        name: str,
        role: str,
        system_prompt: str,
        llm_provider: str = "ollama",
        model_name: str = "llama3.2",
        temperature: float = 0.3,
        max_tokens: int = 2048,
        api_key: Optional[str] = None,
    ):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self._llm = None
        self._init_llm()

    def _init_llm(self):
        """Initialize the LLM client based on provider."""
        import os
        if self.llm_provider == "openai":
            try:
                from langchain_openai import ChatOpenAI
                self._llm = ChatOpenAI(
                    model=self.model_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    api_key=self.api_key or os.getenv("OPENAI_API_KEY"),
                )
            except ImportError:
                raise ImportError("langchain-openai required. Run: pip install langchain-openai")

        elif self.llm_provider == "anthropic":
            try:
                from langchain_anthropic import ChatAnthropic
                self._llm = ChatAnthropic(
                    model=self.model_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    api_key=self.api_key or os.getenv("ANTHROPIC_API_KEY"),
                )
            except ImportError:
                raise ImportError("langchain-anthropic required. Run: pip install langchain-anthropic")

        elif self.llm_provider == "ollama":
            try:
                from langchain_ollama import ChatOllama
                self._llm = ChatOllama(
                    model=self.model_name,
                    temperature=self.temperature,
                )
            except ImportError:
                raise ImportError("langchain-ollama required. Run: pip install langchain-ollama")

        else:
            raise ValueError(f"Unknown LLM provider: {self.llm_provider}")

        logger.info(f"[{self.name}] LLM initialized: {self.llm_provider}/{self.model_name}")

    def __call__(self, state: AgentState) -> AgentState:
        """Entry point called by LangGraph when this node is executed."""
        t0 = time.time()
        logger.info(f"[{self.name}] Starting | task={state['task']!r}")

        try:
            result = self.run(state)
            elapsed = round(time.time() - t0, 3)
            logger.info(f"[{self.name}] Done in {elapsed}s")

            # Track agent in history
            history = list(state.get("agent_history", []))
            history.append(self.name)

            meta = dict(state.get("metadata", {}))
            meta[f"{self.name}_latency"] = elapsed

            return {
                **state,
                **result,
                "active_agent": self.name,
                "agent_history": history,
                "metadata": meta,
            }
        except Exception as e:
            logger.error(f"[{self.name}] Error: {e}", exc_info=True)
            return {**state, "error": f"{self.name} failed: {str(e)}", "active_agent": self.name}

    @abstractmethod
    def run(self, state: AgentState) -> Dict[str, Any]:
        """
        Core agent logic. Implement this in subclasses.

        Args:
            state: Current shared AgentState.

        Returns:
            Partial state dict with updates (merged into full state by __call__).
        """

    def _invoke(self, messages: List) -> str:
        """Call the LLM with a list of messages and return the text response."""
        response = self._llm.invoke(messages)
        return response.content.strip()

    def _build_messages(self, user_content: str, extra_context: Optional[str] = None) -> List:
        """Build a message list with system prompt + optional context + user content."""
        from langchain_core.messages import SystemMessage, HumanMessage
        msgs = [SystemMessage(content=self.system_prompt)]
        if extra_context:
            msgs.append(HumanMessage(content=f"Context:\n{extra_context}"))
        msgs.append(HumanMessage(content=user_content))
        return msgs
