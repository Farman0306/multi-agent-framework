"""
Search Tools
Web search and Wikipedia lookup for the Research Agent.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo (free, no API key required).
    Falls back to Tavily if TAVILY_API_KEY is set.

    Args:
        query:       Search query string.
        max_results: Maximum number of results to return.

    Returns:
        Formatted string of search results.
    """
    import os
    tavily_key = os.getenv("TAVILY_API_KEY")

    if tavily_key:
        return _tavily_search(query, max_results, tavily_key)
    return _duckduckgo_search(query, max_results)


def _duckduckgo_search(query: str, max_results: int) -> str:
    try:
        from duckduckgo_search import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(f"**{r['title']}**\n{r['href']}\n{r['body']}")
        return "\n\n".join(results) if results else "No results found."
    except ImportError:
        raise ImportError("duckduckgo-search required. Run: pip install duckduckgo-search")
    except Exception as e:
        logger.error(f"DuckDuckGo search failed: {e}")
        return f"Search failed: {str(e)}"


def _tavily_search(query: str, max_results: int, api_key: str) -> str:
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=max_results)
        results = []
        for r in response.get("results", []):
            results.append(f"**{r['title']}**\n{r['url']}\n{r['content']}")
        return "\n\n".join(results) if results else "No results found."
    except ImportError:
        raise ImportError("tavily-python required. Run: pip install tavily-python")
    except Exception as e:
        logger.error(f"Tavily search failed: {e}")
        return f"Search failed: {str(e)}"


def wikipedia_search(query: str, sentences: int = 5) -> str:
    """
    Search Wikipedia for a summary of the given topic.

    Args:
        query:     Search query.
        sentences: Number of summary sentences to return.

    Returns:
        Wikipedia summary string.
    """
    try:
        import wikipedia
        try:
            summary = wikipedia.summary(query, sentences=sentences, auto_suggest=True)
            page = wikipedia.page(query, auto_suggest=True)
            return f"**Wikipedia: {page.title}**\n{page.url}\n\n{summary}"
        except wikipedia.DisambiguationError as e:
            # Take first option on disambiguation
            summary = wikipedia.summary(e.options[0], sentences=sentences)
            return f"**Wikipedia (disambiguation → {e.options[0]})**\n\n{summary}"
        except wikipedia.PageError:
            return f"No Wikipedia page found for: {query}"
    except ImportError:
        raise ImportError("wikipedia required. Run: pip install wikipedia")
    except Exception as e:
        logger.error(f"Wikipedia search failed: {e}")
        return f"Wikipedia lookup failed: {str(e)}"
