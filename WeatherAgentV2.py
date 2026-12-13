import json

from web_search_agent import (
    TOOL_SCHEMAS as WEB_TOOL_SCHEMAS,
    available_context_budget,
    call_local_model,
    fetch_page,
    trim_to_token_budget,
    web_search,
)


# 1. DEFINE THE TOOLS (The Hands)
def get_weather(city: str) -> str:
    """Fake local weather lookup; use web_search for other cities."""
    data = {"dehradun": "22°C, Sunny", "london": "12°C, Rainy"}
    return data.get(city.lower(), "Weather unknown locally — try web_search.")


# Map tool names to actual Python functions
available_tools = {
    "get_weather": get_weather,
    "web_search": web_search,
    "fetch_page": fetch_page,
}

# Describe the tools so the local LLM knows WHEN and HOW to use them
tool_schemas = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for Dehradun or London.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city name"}
                },
                "required": ["city"],
            },
        },
    },
    *WEB_TOOL_SCHEMAS,
]


# 2. THE AGENT LOOP (Local LLM + Context-Window Trimming)
def run_agent(user_prompt: str, max_steps: int = 6) -> str:
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Use `get_weather` for Dehradun/London, "
                "`web_search` for current information or other cities, and `fetch_page` "
                "when you need full details from a search result URL."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    for _ in range(max_steps):
        msg = call_local_model(messages, tools=tool_schemas)
        messages.append(msg)

        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return msg.get("content") or ""

        for tool_call in tool_calls:
            func_name = tool_call["function"]["name"]
            raw_args = tool_call["function"].get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

            print(f"[Agent is calling {func_name} with {args}]")

            func = available_tools.get(func_name)
            if func is None:
                raw_result = f"Error: unknown tool '{func_name}'"
            else:
                try:
                    raw_result = str(func(**args))
                except Exception as exc:
                    raw_result = f"Error running {func_name}: {exc}"

            # Trim tool output so it fits in the local model's context window
            budget = available_context_budget(messages)
            trimmed_result = trim_to_token_budget(raw_result, budget)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": trimmed_result,
                }
            )

    return "Agent stopped: reached max steps."


# 3. RUN IT
if __name__ == "__main__":
    print(run_agent("What is the weather in Dehradun and should I carry an umbrella?"))
