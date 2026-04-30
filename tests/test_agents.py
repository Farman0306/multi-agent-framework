"""Tests for agent state and routing logic."""

import pytest
from unittest.mock import MagicMock, patch
from src.graph.state import AgentState
from src.graph.builder import _route_from_supervisor, _route_after_specialist


def _make_state(**kwargs) -> AgentState:
    defaults = {
        "messages": [],
        "task": "test task",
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
        "max_iterations": 10,
        "error": None,
        "is_complete": False,
        "metadata": {},
    }
    return {**defaults, **kwargs}


class TestSupervisorRouting:

    def test_routes_to_researcher(self):
        state = _make_state(next_agent="researcher")
        assert _route_from_supervisor(state) == "researcher"

    def test_routes_to_coder(self):
        state = _make_state(next_agent="coder")
        assert _route_from_supervisor(state) == "coder"

    def test_routes_to_reviewer(self):
        state = _make_state(next_agent="reviewer")
        assert _route_from_supervisor(state) == "reviewer"

    def test_routes_to_analyst(self):
        state = _make_state(next_agent="analyst")
        assert _route_from_supervisor(state) == "analyst"

    def test_routes_to_writer(self):
        state = _make_state(next_agent="writer")
        assert _route_from_supervisor(state) == "writer"

    def test_routes_to_end_on_finish(self):
        state = _make_state(next_agent="FINISH")
        assert _route_from_supervisor(state) == "end"

    def test_routes_to_end_when_complete(self):
        state = _make_state(is_complete=True, next_agent="researcher")
        assert _route_from_supervisor(state) == "end"

    def test_routes_to_end_on_error(self):
        state = _make_state(error="Something failed", next_agent="coder")
        assert _route_from_supervisor(state) == "end"

    def test_routes_to_end_on_unknown_agent(self):
        state = _make_state(next_agent="unknown_agent_xyz")
        assert _route_from_supervisor(state) == "end"


class TestSpecialistRouting:

    def test_returns_to_supervisor_when_not_complete(self):
        state = _make_state(is_complete=False)
        assert _route_after_specialist(state) == "supervisor"

    def test_routes_to_end_when_complete(self):
        state = _make_state(is_complete=True)
        assert _route_after_specialist(state) == "end"

    def test_routes_to_end_on_error(self):
        state = _make_state(error="Agent failed")
        assert _route_after_specialist(state) == "end"


class TestSupervisorAgent:

    def _make_supervisor(self):
        with patch("src.agents.base_agent.BaseAgent._init_llm"):
            from src.agents.supervisor import SupervisorAgent
            supervisor = SupervisorAgent.__new__(SupervisorAgent)
            supervisor.name = "supervisor"
            supervisor.llm_provider = "ollama"
            supervisor.model_name = "llama3.2"
            supervisor._llm = MagicMock()
            return supervisor

    def test_parse_valid_json_decision(self):
        from src.agents.supervisor import SupervisorAgent
        supervisor = self._make_supervisor()
        raw = '{"reasoning": "Need research", "next": "researcher", "instruction": "Find info"}'
        decision = supervisor._parse_decision(raw)
        assert decision["next"] == "researcher"
        assert decision["instruction"] == "Find info"

    def test_parse_json_with_code_fence(self):
        from src.agents.supervisor import SupervisorAgent
        supervisor = self._make_supervisor()
        raw = '```json\n{"next": "coder", "reasoning": "need code", "instruction": "write a script"}\n```'
        decision = supervisor._parse_decision(raw)
        assert decision["next"] == "coder"

    def test_parse_invalid_json_falls_back(self):
        from src.agents.supervisor import SupervisorAgent
        supervisor = self._make_supervisor()
        raw = "I think the researcher should handle this"
        decision = supervisor._parse_decision(raw)
        assert decision["next"] == "researcher"

    def test_build_context_with_outputs(self):
        from src.agents.supervisor import SupervisorAgent
        supervisor = self._make_supervisor()
        state = _make_state(
            research_output="Research findings here",
            code_output="def hello(): pass",
        )
        context = supervisor._build_context(state)
        assert "Research Output" in context
        assert "Code Output" in context

    def test_finish_synthesizes_all_outputs(self):
        from src.agents.supervisor import SupervisorAgent
        supervisor = self._make_supervisor()
        state = _make_state(
            research_output="Findings",
            code_output="Code here",
        )
        result = supervisor._finish(state)
        assert result["is_complete"] is True
        assert "Findings" in result["final_answer"]
        assert "Code here" in result["final_answer"]

    def test_max_iterations_forces_finish(self):
        from src.agents.supervisor import SupervisorAgent
        supervisor = self._make_supervisor()
        state = _make_state(iteration=10, max_iterations=10)
        result = supervisor.run(state)
        assert result["is_complete"] is True


class TestCodeTools:

    def test_execute_safe_code(self):
        from src.tools.code_tools import execute_python
        result = execute_python("print('hello world')")
        assert "hello world" in result

    def test_blocks_os_import(self):
        from src.tools.code_tools import execute_python
        result = execute_python("import os\nprint(os.getcwd())")
        assert "Safety check failed" in result or "not allowed" in result

    def test_blocks_subprocess(self):
        from src.tools.code_tools import execute_python
        result = execute_python("import subprocess\nsubprocess.run(['ls'])")
        assert "Safety check failed" in result or "not allowed" in result

    def test_captures_output(self):
        from src.tools.code_tools import execute_python
        result = execute_python("x = 2 + 2\nprint(f'Result: {x}')")
        assert "Result: 4" in result

    def test_handles_syntax_error(self):
        from src.tools.code_tools import execute_python
        result = execute_python("def broken(:\n    pass")
        assert "Error" in result or "error" in result.lower()


class TestConversationMemory:

    def test_add_and_retrieve(self, tmp_path):
        from src.memory.conversation_memory import ConversationMemory
        mem = ConversationMemory(session_id="test", persist_dir=str(tmp_path))
        mem.add("user", "Hello")
        mem.add("assistant", "Hi there!")
        history = mem.get_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["content"] == "Hi there!"

    def test_window_size_limits_history(self, tmp_path):
        from src.memory.conversation_memory import ConversationMemory
        mem = ConversationMemory(session_id="test2", window_size=3, persist_dir=str(tmp_path))
        for i in range(10):
            mem.add("user", f"message {i}")
        history = mem.get_history()
        assert len(history) == 3

    def test_clear(self, tmp_path):
        from src.memory.conversation_memory import ConversationMemory
        mem = ConversationMemory(session_id="test3", persist_dir=str(tmp_path))
        mem.add("user", "test")
        mem.clear()
        assert len(mem) == 0

    def test_context_string_format(self, tmp_path):
        from src.memory.conversation_memory import ConversationMemory
        mem = ConversationMemory(session_id="test4", persist_dir=str(tmp_path))
        mem.add("user", "What is LangGraph?")
        mem.add("assistant", "LangGraph is a framework.")
        ctx = mem.get_context_string()
        assert "[USER]" in ctx
        assert "[ASSISTANT]" in ctx
