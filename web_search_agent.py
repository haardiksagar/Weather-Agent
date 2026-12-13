"""Local LLM Web Search Agent (Function Calling + Context-Window Trimming).

Works out-of-the-box with Ollama, LM Studio, llama.cpp, or any OpenAI-compatible
local server using only `requests`, `beautifulsoup4`, and `tiktoken`.

Usage:
    python web_search_agent.py "What is the latest Python release?"
    python web_search_agent.py   # interactive mode
"""

import json
import os
import re
import sys
from urllib.parse import parse_qs, unquote, urlparse

import requests
import tiktoken
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Configuration (override via environment variables if needed)
# ---------------------------------------------------------------------------
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:latest")

# Context window budget for your local model (e.g. 4096, 8192, 16384)
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "8192"))
RESPONSE_RESERVE_TOKENS = int(os.getenv("RESPONSE_RESERVE_TOKENS", "1024"))
MAX_TOOL_RESULT_TOKENS = int(os.getenv("MAX_TOOL_RESULT_TOKENS", "2500"))

HTTP_TIMEOUT = 15
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Token counting & context-window trimming
# ---------------------------------------------------------------------------
def _get_encoder():
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


_ENCODER = _get_encoder()


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken, falling back to ~4 chars/token."""
    if not text:
        return 0
    if _ENCODER is not None:
        return len(_ENCODER.encode(text))
    return max(1, len(text) // 4)


def trim_to_token_budget(text: str, max_tokens: int) -> str:
    """Trim text so it fits within `max_tokens`, ending cleanly when possible."""
    if max_tokens <= 0:
        return ""
    if count_tokens(text) <= max_tokens:
        return text

    suffix = "\n...[truncated to fit context window]"
    content_budget = max(1, max_tokens - count_tokens(suffix))

    if _ENCODER is not None:
        tokens = _ENCODER.encode(text)
        trimmed = _ENCODER.decode(tokens[:content_budget])
    else:
        trimmed = text[: content_budget * 4]

    # Try to end at a clean newline or sentence boundary
    last_break = max(trimmed.rfind("\n"), trimmed.rfind(". "))
    if last_break > len(trimmed) * 0.6:
        trimmed = trimmed[: last_break + 1]

    return trimmed.rstrip() + suffix


def available_context_budget(messages: list[dict]) -> int:
    """Calculate how many tokens remain for new tool output."""
    used = sum(count_tokens(json.dumps(m, ensure_ascii=False)) for m in messages)
    remaining = MAX_CONTEXT_TOKENS - RESPONSE_RESERVE_TOKENS - used
    return max(256, min(MAX_TOOL_RESULT_TOKENS, remaining))


# ---------------------------------------------------------------------------
# Web Search & Page Fetching Tools
# ---------------------------------------------------------------------------
def _clean_ddg_url(href: str) -> str:
    """Extract the real target URL from a DuckDuckGo redirect link."""
    if "uddg=" in href:
        parsed = urlparse(href)
        qs = parse_qs(parsed.query)
        if "uddg" in qs:
            return unquote(qs["uddg"][0])
    return href


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web via DuckDuckGo HTML and return formatted results."""
    max_results = max(1, min(int(max_results), 10))
    resp = requests.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers={"User-Agent": USER_AGENT},
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    results = []
    for item in soup.select(".result"):
        title_el = item.select_one(".result__a")
        snippet_el = item.select_one(".result__snippet")
        if not title_el:
            continue
        title = title_el.get_text(" ", strip=True)
        url = _clean_ddg_url(title_el.get("href", ""))
        snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
        results.append(f"- {title}\n  URL: {url}\n  Snippet: {snippet}")
        if len(results) >= max_results:
            break

    if not results:
        return f"No web results found for: {query}"
    return "\n\n".join(results)


def fetch_page(url: str) -> str:
    """Fetch a web page and extract readable plain text."""
    resp = requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    text = soup.get_text("\n", strip=True)
    # Collapse excessive blank lines/whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text or "Page contained no readable text."


AVAILABLE_TOOLS = {
    "web_search": web_search,
    "fetch_page": fetch_page,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current information, facts, news, or URLs. "
                "Use this whenever you need up-to-date information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results to return (1-10, default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "Fetch and read the text content of a specific webpage URL "
                "(useful after web_search when a snippet is not detailed enough)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full http(s) URL to fetch.",
                    }
                },
                "required": ["url"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Local LLM Client & Agent Loop
# ---------------------------------------------------------------------------
def call_local_model(messages: list[dict], tools: list[dict] | None = None) -> dict:
    """Call an OpenAI-compatible local model endpoint (Ollama, LM Studio, etc.)."""
    url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLM_API_KEY}",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "tools": TOOL_SCHEMAS if tools is None else tools,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]


def run_agent(user_prompt: str, max_steps: int = 6) -> str:
    """Run the function-calling loop with context-window trimming."""
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with web search tools. "
                "Use `web_search` for current events or facts you are unsure about, "
                "and `fetch_page` if you need full details from a search result URL. "
                "Cite your sources (URLs) in the final answer."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    for _ in range(max_steps):
        msg = call_local_model(messages)
        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return msg.get("content") or ""

        for tool_call in tool_calls:
            func_name = tool_call["function"]["name"]
            raw_args = tool_call["function"].get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

            print(f"[Tool call] {func_name}({args})")

            func = AVAILABLE_TOOLS.get(func_name)
            if func is None:
                raw_result = f"Error: unknown tool '{func_name}'"
            else:
                try:
                    raw_result = str(func(**args))
                except Exception as exc:
                    raw_result = f"Error running {func_name}: {exc}"

            budget = available_context_budget(messages)
            trimmed_result = trim_to_token_budget(raw_result, budget)
            print(
                f"[Context] Raw tokens: {count_tokens(raw_result)} -> "
                f"Trimmed tokens: {count_tokens(trimmed_result)} (budget: {budget})"
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": trimmed_result,
                }
            )

    return "Agent stopped: reached max steps."


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(run_agent(query))
    else:
        print(f"Local Web Search Agent (model={LLM_MODEL}, endpoint={LLM_BASE_URL})")
        print("Type a question or 'exit' to quit.\n")
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in {"exit", "quit"}:
                break
            answer = run_agent(user_input)
            print(f"\nAssistant:\n{answer}\n")
