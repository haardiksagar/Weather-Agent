import json
import os
import requests
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY", "YOUR_GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

_WMO_CONDITIONS = {
    0: "Sunny",
    1: "Mainly sunny",
    2: "Partly cloudy",
    3: "Cloudy",
    45: "Foggy",
    48: "Foggy",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    56: "Freezing drizzle",
    57: "Freezing drizzle",
    61: "Light rain",
    63: "Rainy",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Freezing rain",
    71: "Light snow",
    73: "Snowy",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Rain showers",
    81: "Rain showers",
    82: "Heavy showers",
    85: "Snow showers",
    86: "Snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Thunderstorm with hail",
}

# 1. DEFINE THE TOOLS (The Hands)
def get_weather(city: str) -> str:
    """Get real-time temperature and condition for a city via Open-Meteo (no API key needed)."""
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geo.raise_for_status()
        results = geo.json().get("results")
        if not results:
            return f"City not found: {city}"

        lat = results[0]["latitude"]
        lon = results[0]["longitude"]

        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,weather_code",
            },
            timeout=10,
        )
        weather.raise_for_status()
        current = weather.json()["current"]
        temp = round(current["temperature_2m"])
        condition = _WMO_CONDITIONS.get(current["weather_code"], "Unknown")
        return f"{temp}°C, {condition}"
    except requests.RequestException as exc:
        return f"Weather lookup failed: {exc}"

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
        # response = client.chat.completions.create(
        #     model="gpt-4o-mini",
        #     messages=messages,
        #     tools=tool_schemas
        # )

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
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