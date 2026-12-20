import os
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

os.environ["GOOGLE_API_KEY"] = "YOUR_GEMINI_API_KEY"

# 1. DEFINE TOOLS & BIND THEM TO THE MODEL
@tool
def get_weather(city: str) -> str:
    """Get the current weather for a given city."""
    data = {"dehradun": "22°C, Sunny", "london": "12°C, Rainy"}
    return data.get(city.lower(), "Weather unknown")

tools = [get_weather]
model = init_chat_model("google_genai:gemini-2.5-flash-lite").bind_tools(tools)

# 2. DEFINE THE NODES (The workers)
def brain_node(state: MessagesState):
    """Calls the LLM with the current conversation history."""
    response = model.invoke(state["messages"])
    return {"messages": [response]}  # Appends the reply to State

tool_node = ToolNode(tools)          # Prebuilt node that executes requested tools

# 3. WIRE THE GRAPH (The flowchart)
graph = StateGraph(MessagesState)

graph.add_node("brain", brain_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "brain")                    # Always start at the Brain
graph.add_conditional_edges(                      # Decision point:
    "brain",
    tools_condition,                              # Did Brain ask for a tool?
    {"tools": "tools", "__end__": END}            # Yes -> tools | No -> END
)
graph.add_edge("tools", "brain")                  # After tools run, loop back to Brain

# 4. COMPILE & RUN
app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "graph-1"}, "recursion_limit": 10}
result = app.invoke(
    {"messages": [{"role": "user", "content": "Weather in Dehradun? Need an umbrella?"}]},
    config=config
)
print(result["messages"][-1].text)