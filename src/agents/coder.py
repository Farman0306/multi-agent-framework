"""
Coder Agent
Writes, debugs, and explains code across multiple languages.
"""

import logging
from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.graph.state import AgentState

logger = logging.getLogger(__name__)

CODER_SYSTEM_PROMPT = """You are an expert Software Engineer and Coding Agent. Your responsibilities:
1. Write clean, efficient, well-documented code
2. Debug existing code and explain root causes
3. Follow best practices: type hints, docstrings, error handling
4. Support Python, JavaScript, TypeScript, SQL, Bash, and more
5. Always include usage examples in your code
6. Prefer readability over cleverness

Format code in proper markdown code blocks with the language specified.
"""


class CoderAgent(BaseAgent):
    """
    Coder Agent — writes, debugs, and explains code.

    Tools available:
        - code_executor: Safely execute Python code in a sandbox

    Returns code in `code_output`.
    """

    def __init__(self, llm_provider: str = "ollama", model_name: str = "llama3.2", **kwargs):
        super().__init__(
            name="coder",
            role="software engineer",
            system_prompt=CODER_SYSTEM_PROMPT,
            llm_provider=llm_provider,
            model_name=model_name,
            temperature=0.1,   # Low temp for deterministic code
            **kwargs,
        )

    def run(self, state: AgentState) -> Dict[str, Any]:
        task = state["task"]
        research = state.get("research_output", "")

        messages = self._build_messages(
            f"Complete the following coding task:\n\n{task}",
            extra_context=research if research else None,
        )
        code_output = self._invoke(messages)

        # Optionally execute Python code
        execution_result = self._try_execute(code_output)
        if execution_result:
            code_output += f"\n\n**Execution Output:**\n```\n{execution_result}\n```"

        from langchain_core.messages import AIMessage
        return {
            "code_output": code_output,
            "messages": [AIMessage(content=code_output, name=self.name)],
        }

    def _try_execute(self, code_output: str) -> str:
        """Extract and safely execute any Python code blocks."""
        import re
        python_blocks = re.findall(r"```python\n(.*?)```", code_output, re.DOTALL)
        if not python_blocks:
            return ""

        code = python_blocks[0]  # Execute first block only
        try:
            from src.tools.code_tools import execute_python
            result = execute_python(code)
            return result
        except Exception as e:
            logger.warning(f"[coder] Code execution skipped: {e}")
            return ""
