# Weather Agent

A small learning repository exploring how AI tool-calling agents work in Python—starting from a minimal OpenAI-style agent loop and progressing to local LLMs (Ollama), real-time weather APIs (Open-Meteo), web search, and LangChain / LangGraph.

## Project Files

| File | Description |
| :--- | :--- |
| `WeatherAgent.py` | Minimal tool-calling agent loop using the `openai` SDK (`gpt-4o-mini`) and a mock `get_weather` lookup. |
| `WeatherAgentV2.py` | Local LLM agent using `web_search_agent.py` helpers, combining `get_weather` with `web_search` and `fetch_page` plus token-budget trimming. |
| `WeatherAgentV3.py` | Real-time weather agent using Groq's OpenAI-compatible API (`openai/gpt-oss-120b`) and the Open-Meteo geocoding/forecast APIs (no weather API key required). |
| `web_search_agent.py` | Standalone local LLM agent (Ollama, LM Studio, or `llama.cpp`) with DuckDuckGo HTML search, `BeautifulSoup` page fetching, and `tiktoken` context-window trimming. |
| `LangChainWeatherAgent.py` | Multi-turn weather agent built with LangChain `create_agent`, `@tool`, `InMemorySaver`, and Gemini (`gemini-2.5-flash-lite`). |
| `LangChainWeatherAgentV2.py` | Explicit LangGraph `StateGraph` implementation with `brain` and `ToolNode` nodes, `tools_condition` routing, and `InMemorySaver` memory. |

## Quick Start (Run via Shell)

1. **Clone the repository and enter the project folder:**
   ```bash
   git clone https://github.com/haardiksagar/Weather-Agent.git
   cd "Weather-Agent"
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux (Bash/Zsh):**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install openai requests beautifulsoup4 tiktoken langchain langchain-google-genai langgraph python-dotenv
   ```

4. **Add your API key to `.env` (or export it in your shell):**
   Create a `.env` file in the project root (already ignored by `.gitignore`) and add the key for the script you want to run:
   ```env
   GROQ_API_KEY=your_groq_api_key
   GOOGLE_API_KEY=your_gemini_api_key
   ```
   Or set it directly in your terminal session:
   - **PowerShell:** `$env:GROQ_API_KEY="your_groq_api_key"`
   - **macOS / Linux:** `export GROQ_API_KEY="your_groq_api_key"`

5. **Run a script from the shell:**
   ```bash
   python WeatherAgentV3.py
   ```

### Run `WeatherAgentV3.py` Separately (Windows PowerShell)

If you want to run `WeatherAgentV3.py` directly using the `.venv` Python executable without activating the virtual environment first:

```powershell
.\.venv\Scripts\python.exe WeatherAgentV3.py
```

## Prerequisites

- Python 3.10+
- Optional: [Ollama](https://ollama.com/) (for local models in `WeatherAgentV2.py` and `web_search_agent.py`)

Install the dependencies you need for the scripts you want to run:

```bash
pip install openai requests beautifulsoup4 tiktoken langchain langchain-google-genai langgraph
```

## Configuration

Set the relevant API keys / environment variables depending on which script you run:

- **OpenAI (`WeatherAgent.py`)**: Replace `"YOUR_API_KEY"` in `WeatherAgent.py` (or configure `OPENAI_API_KEY`).
- **Groq (`WeatherAgentV3.py`)**:
  ```bash
  # PowerShell
  $env:GROQ_API_KEY="your_groq_api_key"
  ```
- **Google Gemini (`LangChainWeatherAgent.py`, `LangChainWeatherAgentV2.py`)**: Set `GOOGLE_API_KEY` in the script or your environment.
- **Local LLM (`WeatherAgentV2.py`, `web_search_agent.py`)**: Defaults to Ollama at `http://localhost:11434/v1` with `llama3.1:latest`. Override with:
  - `LLM_BASE_URL` (default: `http://localhost:11434/v1`)
  - `LLM_API_KEY` (default: `ollama`)
  - `LLM_MODEL` (default: `llama3.1:latest`)
  - `MAX_CONTEXT_TOKENS` (default: `8192`)

## Usage

Run any of the agent scripts directly:

```bash
# Minimal OpenAI agent loop
python WeatherAgent.py

# Local LLM + web search + weather
python WeatherAgentV2.py

# Real-time Open-Meteo weather with Groq
python WeatherAgentV3.py

# Standalone local web search agent (CLI prompt or interactive mode)
python web_search_agent.py "What is the latest Python release?"
python web_search_agent.py

# LangChain / LangGraph agents
python LangChainWeatherAgent.py
python LangChainWeatherAgentV2.py
```
