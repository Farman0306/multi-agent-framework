from setuptools import setup, find_packages

setup(
    name="multi-agent-framework",
    version="1.0.0",
    description="Production-grade multi-agent AI framework built with LangGraph",
    author="Farman",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "langgraph>=0.2.0",
        "langchain>=0.2.0",
        "langchain-openai>=0.1.0",
        "langchain-anthropic>=0.1.0",
        "langchain-ollama>=0.1.0",
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.29.0",
        "pydantic>=2.0.0",
        "duckduckgo-search>=6.0.0",
        "wikipedia-api>=0.7.0",
        "PyYAML>=6.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": ["pytest>=8.0.0", "pytest-cov>=5.0.0"],
    },
)
