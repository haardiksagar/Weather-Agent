import os
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

os.environ["GOOGLE_API_KEY"] = "YOUR_GEMINI_API_KEY"

# 1. DEFINE THE TOOL (No manual JSON schema needed!)
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""  # <-- The LLM reads this!
    data = {"dehradun": "22°C, Sunny", "london": "12°C, Rainy"}
    return data.get(city.lower(), "Weather unknown")

# 2. CREATE THE AGENT (Brain + Hands + Memory in one call)
agent = create_agent(
    model="google_genai:gemini-2.5-flash-lite",  # Provider:Model string
    tools=[get_weather],
    system_prompt="You are a helpful assistant. Use tools when needed.",
    checkpointer=InMemorySaver(),                # Enables conversation memory
)

# 3. RUN IT (thread_id identifies the conversation)
config = {"configurable": {"thread_id": "chat-1"}}

res1 = agent.invoke(
    {"messages": [{"role": "user", "content": "Weather in Dehradun? Do I need an umbrella?"}]},
    config=config
)
print("Turn 1:", res1["messages"][-1].text)

# Follow-up question — it remembers we are talking about weather & umbrellas!
res2 = agent.invoke(
    {"messages": [{"role": "user", "content": "What about London?"}]},
    config=config
)
print("Turn 2:", res2["messages"][-1].text)

""" 
Because res1["messages"] holds every step of the conversation in order,
 not just the final answer.

For Turn 1, res1["messages"] looks like this:

res1["messages"][0] → User message: "Weather in Dehradun? Do I need an umbrella?"
res1["messages"][1] → AI tool request: asks to call get_weather(city="Dehradun") (has no final answer text yet)
res1["messages"][2] → Tool result: "22°C, Sunny"
res1["messages"][3] ([-1]) → AI final reply: "It's 22°C and sunny in Dehradun, so you don't need an umbrella."

In Python, [-1] means "the last item in the list"—which is always 
the assistant's final answer after all tool calls have finished. 
(And on Turn 2, res2["messages"] is even longer because it includes 
Turn 1's messages plus Turn 2's steps, so [-1] still reliably grabs 
only the newest reply.)
"""