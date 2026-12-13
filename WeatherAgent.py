import json
from openai import OpenAI

client = OpenAI(api_key="YOUR_API_KEY")

# 1. DEFINE THE TOOLS (The Hands)
def get_weather(city: str) -> str:
    """Fake weather API for this example."""
    data = {"dehradun": "22°C, Sunny", "london": "12°C, Rainy"}
    return data.get(city.lower(), "Weather unknown")

# Map tool names to actual Python functions
available_tools = {
    "get_weather": get_weather
}

# Describe the tool so the LLM knows WHEN and HOW to use it
tool_schemas = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "The city name"}
                },
                "required": ["city"],
            },
        },
    }
]

# 2. THE AGENT LOOP
def run_agent(user_prompt: str):
    # Memory starts with instructions and the user's goal
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when needed."},
        {"role": "user", "content": user_prompt}
    ]

    # Limit loops to 5 so the agent can't get stuck forever
    for step in range(5):
        # Ask the Brain what to do next
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tool_schemas
        )

        #IF I WANTED 3 responses instead of 1 like by default 

        # response = client.chat.completions.create(
        #     model="gpt-4o-mini",
        #     messages=[{"role": "user", "content": "Give me a tagline for a weather app."}],
        #     n=3,  # Ask for 3 different replies instead of the default 1
        # )
        
        msg = response.choices[0].message
        messages.append(msg)  # Save the Brain's thought to memory

        # If the Brain didn't ask for a tool, we are DONE!
        if not msg.tool_calls:
            return msg.content

        # Otherwise, run every tool the Brain asked for
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            
            print(f"[Agent is calling {func_name} with {args}]")
            # The f stands for f-string (formatted string literal) in Python. 
            # It tells Python to replace {func_name} and {args} with their 
            # actual variable values.
            
            # Output: [Agent is calling get_weather with {'city': 'Dehradun'}]
            
            # Run the actual Python function
            result = available_tools[func_name](**args)

            # Feed the tool's result back into Memory
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })

    return "Agent stopped: reached max steps."

# 3. RUN IT
print(run_agent("What is the weather in Dehradun and should I carry an umbrella?"))