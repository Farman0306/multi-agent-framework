"""
Code Reviewer Agent
Reviews code for quality, security, and best practices.
"""

import logging
from typing import Dict, Any
from src.agents.base_agent import BaseAgent
from src.graph.state import AgentState

logger = logging.getLogger(__name__)

REVIEWER_SYSTEM_PROMPT = """You are a Senior Code Reviewer. Your job is to review code for:

1. **Correctness** — Does it do what it's supposed to do?
2. **Security** — SQL injection, XSS, hardcoded secrets, insecure dependencies
3. **Performance** — Unnecessary loops, inefficient queries, memory leaks
4. **Readability** — Naming, structure, comments, complexity
5. **Best Practices** — Design patterns, SOLID principles, error handling
6. **Test Coverage** — Are edge cases handled? Are tests suggested?

Structure your review as:
- ✅ Strengths
- ⚠️ Issues (with severity: HIGH / MEDIUM / LOW)
- 💡 Suggestions
- 📝 Summary score (1-10)
"""


class ReviewerAgent(BaseAgent):
    """
    Reviewer Agent — performs code quality and security review.

    Returns review feedback in `review_output`.
    """

    def __init__(self, llm_provider: str = "ollama", model_name: str = "llama3.2", **kwargs):
        super().__init__(
            name="reviewer",
            role="code reviewer",
            system_prompt=REVIEWER_SYSTEM_PROMPT,
            llm_provider=llm_provider,
            model_name=model_name,
            temperature=0.2,
            **kwargs,
        )

    def run(self, state: AgentState) -> Dict[str, Any]:
        task = state["task"]
        code = state.get("code_output", "")

        if not code:
            logger.warning("[reviewer] No code output to review. Reviewing task description.")
            content = task
        else:
            content = f"Review the following code:\n\n{code}"

        messages = self._build_messages(content)
        review = self._invoke(messages)

        from langchain_core.messages import AIMessage
        return {
            "review_output": review,
            "messages": [AIMessage(content=review, name=self.name)],
        }
