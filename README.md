# Multi-Agent Framework 🤖🧠

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-orange)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> A **production-grade multi-agent AI framework** built with **LangGraph**, featuring a Supervisor that intelligently routes tasks to specialist agents: Researcher, Coder, Code Reviewer, Data Analyst, and Writer.

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Architecture](#-architecture)
- [Agents](#-agents)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Configuration](#-configuration)
- [API Reference](#-api-reference)
- [Docker](#-docker)
- [Tech Stack](#-tech-stack)

---

## 🧠 Overview

This framework implements a **Supervisor-Worker multi-agent pattern** using LangGraph's stateful `StateGraph`. A central **Supervisor Agent** analyzes each task and dynamically routes it to the most suitable specialist agent(s), with results flowing back through the supervisor for synthesis.

The system supports **multi-turn conversations** via LangGraph's `MemorySaver` checkpointer, **real-time streaming** of agent events, and a clean **FastAPI REST interface**.

---

## 🏗️ Architecture

```
User Task
    │
    ▼
┌──────────────────────────────────────────────────┐
│                   SUPERVISOR                      │
│  • Classifies task type                           │
│  • Routes to specialist agent(s)                  │
│  • Synthesizes final answer                       │
│  • Enforces max_iterations guard                  │
└─────┬────────┬────────┬────────┬────────┬────────┘
      │        │        │        │        │
      ▼        ▼        ▼        ▼        ▼
 researcher  coder  reviewer  analyst  writer
      │        │        │        │        │
      └────────┴────────┴────────┴────────┘
                        │
                        ▼ (back to supervisor)
                   SYNTHESIZE
                        │
                        ▼
                   FINAL ANSWER
```

### Shared State (AgentState)

All agents communicate through a single **typed state dict** that flows through the graph:

| Field | Description |
|-------|-------------|
| `messages` | Full message history (append-only) |
| `task` | Current task/instruction |
| `next_agent` | Supervisor's routing decision |
| `research_output` | Output from Researcher |
| `code_output` | Output from Coder |
| `review_output` | Output from Reviewer |
| `analysis_output` | Output from Analyst |
| `final_answer` | Synthesized final response |
| `iteration` | Cycle counter (prevents infinite loops) |
| `is_complete` | Completion flag |

---

## 🤖 Agents

| Agent | Role | Tools |
|-------|------|-------|
| **Supervisor** | Orchestrates routing and synthesis | — |
| **Researcher** | Web search and information synthesis | DuckDuckGo, Tavily, Wikipedia |
| **Coder** | Code generation, debugging, explanation | Python sandbox executor |
| **Reviewer** | Code review: quality, security, best practices | — |
| **Analyst** | Data analysis, statistics, insights | Pandas/NumPy code generation |
| **Writer** | Reports, documentation, summaries | — |

---

## 📁 Project Structure

```
multi-agent-framework/
├── src/
│   ├── agents/
│   │   ├── base_agent.py         # Abstract base class for all agents
│   │   ├── supervisor.py         # Supervisor — routes and synthesizes
│   │   ├── researcher.py         # Research Agent — web search
│   │   ├── coder.py              # Coder Agent — code generation
│   │   ├── reviewer.py           # Reviewer Agent — code review
│   │   ├── analyst.py            # Analyst Agent — data analysis
│   │   └── writer.py             # Writer Agent — reports & docs
│   ├── graph/
│   │   ├── state.py              # AgentState TypedDict definition
│   │   └── builder.py            # LangGraph StateGraph construction
│   ├── tools/
│   │   ├── search_tools.py       # Web search (DuckDuckGo / Tavily / Wikipedia)
│   │   └── code_tools.py         # Sandboxed Python code executor
│   ├── memory/
│   │   └── conversation_memory.py # Session-based conversation memory
│   └── orchestrator.py           # ✨ High-level MultiAgentOrchestrator
├── api/
│   ├── main.py                   # FastAPI app + lifespan startup
│   └── models/schemas.py         # Pydantic request/response schemas
├── tests/
│   └── test_agents.py            # Unit tests for agents, tools, memory, routing
├── configs/
│   └── config.yaml               # Full framework configuration
├── data/outputs/                 # Agent outputs and session files
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Farman0306/multi-agent-framework.git
cd multi-agent-framework

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env — API keys are optional if using Ollama
```

### 3. Start Ollama (local LLM, free)

```bash
ollama pull llama3.2
ollama serve
```

### 4. Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

Open **http://localhost:8000/docs** for interactive Swagger UI.

### 5. Run a Task

```bash
curl -X POST http://localhost:8000/run \
  -H "Content-Type: application/json" \
  -d '{"task": "Research the latest trends in LLM agents and write a report"}'
```

### 6. Use in Python

```python
from src.orchestrator import MultiAgentOrchestrator

orchestrator = MultiAgentOrchestrator(
    llm_provider="ollama",
    model_name="llama3.2",
)

# Research task — Supervisor routes to Researcher → Writer
result = orchestrator.run("What are the key differences between LangGraph and AutoGen?")
print(result["final_answer"])
print("Agents used:", result["agent_history"])
print(f"Completed in {result['latency_seconds']}s")

# Coding task — Supervisor routes to Coder → Reviewer
result = orchestrator.run("Write a Python function to implement binary search with tests")
print(result["code_output"])
print(result["review_output"])

# Stream events in real-time
for event in orchestrator.stream("Analyze the pros and cons of microservices vs monolith"):
    print(f"[{event['node']}] {event['output_preview'][:80]}")
```

---

## ⚙️ Configuration

Edit `configs/config.yaml`:

```yaml
agents:
  llm_provider: ollama        # openai | anthropic | ollama
  model_name: llama3.2
  supervisor_model: llama3.2  # Use a stronger model for supervisor
  use_memory: true
  max_iterations: 10

tools:
  search_provider: duckduckgo  # duckduckgo (free) | tavily
  code_execution: true
```

### Provider Options

| LLM Provider | Models | API Key Required |
|---|---|---|
| `ollama` | llama3.2, mistral, codellama | ❌ Free & local |
| `openai` | gpt-4o, gpt-4-turbo | ✅ `OPENAI_API_KEY` |
| `anthropic` | claude-3-5-sonnet | ✅ `ANTHROPIC_API_KEY` |

---

## 📡 API Reference

### `POST /run`

Run a task through the multi-agent pipeline.

```json
{
  "task": "Write a Python web scraper for news headlines",
  "session_id": "user_abc123"
}
```

**Response:**
```json
{
  "final_answer": "Here is a comprehensive Python web scraper...",
  "agent_history": ["supervisor", "researcher", "coder", "reviewer", "supervisor"],
  "code_output": "```python\nimport requests...",
  "review_output": "✅ Strengths: ...",
  "iterations": 3,
  "latency_seconds": 12.4,
  "session_id": "user_abc123",
  "model": "ollama/llama3.2"
}
```

---

### `POST /run/stream`

Stream agent events via Server-Sent Events.

```bash
curl -N -X POST http://localhost:8000/run/stream \
  -H "Content-Type: application/json" \
  -d '{"task": "Explain transformer attention mechanism"}'
```

**Events:**
```json
{"node": "supervisor", "active_agent": "supervisor", "is_complete": false, "output_preview": "Routing to researcher..."}
{"node": "researcher", "active_agent": "researcher", "is_complete": false, "output_preview": "Transformers use self-attention..."}
{"node": "supervisor", "active_agent": "supervisor", "is_complete": true, "output_preview": ""}
```

---

### `GET /graph/diagram`

```json
{"diagram": "flowchart TD\n  supervisor --> researcher\n  ..."}
```

---

## 🐳 Docker

```bash
docker-compose up --build
```

---

## 🧪 Tests

```bash
pytest tests/ -v --cov=src --cov-report=html
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM Interface | LangChain (OpenAI / Anthropic / Ollama) |
| Web Search | DuckDuckGo / Tavily / Wikipedia |
| Code Execution | Custom Python sandbox |
| Memory | LangGraph MemorySaver + JSON persistence |
| API | FastAPI + Uvicorn |
| Containerization | Docker + Docker Compose |
| Testing | pytest + pytest-cov |

---

<p align="center">Built with ❤️ by <strong>Farman</strong></p>
