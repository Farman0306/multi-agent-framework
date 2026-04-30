"""
Conversation Memory
Manages short-term and long-term memory for the multi-agent system.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Manages conversation history for multi-turn interactions.

    Features:
        - Sliding window short-term memory
        - JSON-based long-term persistence
        - Session management

    Example:
        memory = ConversationMemory(session_id="user_123", window_size=10)
        memory.add("user", "What is LangGraph?")
        memory.add("assistant", "LangGraph is a framework for...")
        history = memory.get_history()
    """

    def __init__(
        self,
        session_id: str = "default",
        window_size: int = 20,
        persist_dir: str = "./data/outputs/sessions",
    ):
        self.session_id = session_id
        self.window_size = window_size
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._messages: List[Dict[str, Any]] = []
        self._load()

    def add(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a message to memory."""
        entry = {
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
        }
        self._messages.append(entry)
        self._save()

    def get_history(self, last_n: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return the last N messages (default: window_size)."""
        n = last_n or self.window_size
        return self._messages[-n:]

    def get_context_string(self, last_n: Optional[int] = None) -> str:
        """Return conversation history as a formatted string."""
        history = self.get_history(last_n)
        lines = []
        for msg in history:
            lines.append(f"[{msg['role'].upper()}]: {msg['content']}")
        return "\n".join(lines)

    def clear(self):
        """Clear all messages for this session."""
        self._messages = []
        self._save()
        logger.info(f"[memory] Session {self.session_id} cleared")

    def _save(self):
        path = self.persist_dir / f"{self.session_id}.json"
        with open(path, "w") as f:
            json.dump({"session_id": self.session_id, "messages": self._messages}, f, indent=2)

    def _load(self):
        path = self.persist_dir / f"{self.session_id}.json"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
                self._messages = data.get("messages", [])
            logger.info(f"[memory] Loaded {len(self._messages)} messages for session {self.session_id}")

    def __len__(self):
        return len(self._messages)

    def __repr__(self):
        return f"ConversationMemory(session={self.session_id}, messages={len(self._messages)})"
