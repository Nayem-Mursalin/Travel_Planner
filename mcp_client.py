import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

BASE_DIR = Path(__file__).resolve().parent

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
AVIATION_STACK_API_KEY = os.getenv("AVIATIONSTACK_API_KEY", "")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Lightweight LLM for destination extraction
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
    max_tokens=100,
)

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}",
        },
        "aviationstack": {
            "transport": "stdio",
            "command": "uvx",
            "args": ["aviationstack-mcp"],
            "env": {"AVIATION_STACK_API_KEY": AVIATION_STACK_API_KEY},
        },
        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(BASE_DIR / "custom_weather_mcp_server.py")],
            "env": {"OPENWEATHER_API_KEY": OPENWEATHER_API_KEY},
        },
    }
)

# Cached MCP tools
_tools_initialized = False
search_tool = None
weather_tool = None
forecast_tool = None
aviation_tools = {}


async def get_all_tools():
    tools = await client.get_tools()
    print("\nAvailable MCP Tools:\n")
    for tool in tools:
        print(tool.name)
    return tools


async def initialize_mcp():
    global _tools_initialized, search_tool, weather_tool, forecast_tool, aviation_tools

    if _tools_initialized:
        return

    tools = await client.get_tools()

    print("\nAvailable MCP Tools:\n")
    for tool in tools:
        print(tool.name)

    tool_map = {tool.name: tool for tool in tools}
    search_tool = tool_map.get("tavily_search")
    weather_tool = tool_map.get("get_current_weather")
    forecast_tool = tool_map.get("get_forecast")
    aviation_tools = {
        name: tool
        for name, tool in tool_map.items()
        if name not in {"tavily_search", "get_current_weather", "get_forecast"}
    }
    _tools_initialized = True


async def initialize_weather_tools():
    await initialize_mcp()


def _extract_raw_text(raw_result) -> str:
    """Unwrap MCP content blocks (e.g., list of {'type': 'text', 'text': ...}) into a string."""
    if isinstance(raw_result, str):
        return raw_result
    if isinstance(raw_result, list):
        parts = []
        for item in raw_result:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(raw_result)


def _format_tavily_output(raw_result, max_chars: int = 1800) -> str:
    """Format and truncate Tavily MCP output to stay well within LLM TPM limits."""
    text = _extract_raw_text(raw_result)
    data = None

    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        data = raw_result if isinstance(raw_result, (dict, list)) else None

    items = None
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        items = data["results"]
    elif isinstance(data, list) and data and isinstance(data[0], dict) and "title" in data[0]:
        items = data

    if items:
        formatted = []
        for i, item in enumerate(items[:5], 1):
            title = item.get("title", "Unknown")
            url = item.get("url", "")
            snippet = str(item.get("content") or item.get("snippet") or "").strip()
            if len(snippet) > 250:
                snippet = snippet[:250].rsplit(" ", 1)[0] + "..."
            formatted.append(f"{i}. **{title}**\n   {url}\n   {snippet}")
        return "\n\n".join(formatted)[:max_chars]

    return text[:max_chars]


async def tavily_mcp_search(query: str) -> str:
    await initialize_mcp()
    if search_tool is None:
        raise ValueError("MCP tool 'tavily_search' is unavailable.")

    try:
        result = await search_tool.ainvoke({"query": query, "max_results": 3})
    except Exception:
        result = await search_tool.ainvoke({"query": query})

    return _format_tavily_output(result, max_chars=1800)


async def aviation_mcp_call(tool_name: str, tool_args: dict | None = None):
    await initialize_mcp()
    tool = aviation_tools.get(tool_name)
    if tool is None:
        raise ValueError(f"Aviation MCP tool '{tool_name}' not found.")
    return await tool.ainvoke(tool_args or {})


async def weather_mcp_search(city: str):
    await initialize_mcp()
    if weather_tool is None:
        raise ValueError("MCP tool 'get_current_weather' is unavailable.")
    result = await weather_tool.ainvoke({"city": city})
    return _extract_raw_text(result)[:600]


async def forecast_mcp_search(city: str):
    await initialize_mcp()
    if forecast_tool is None:
        raise ValueError("MCP tool 'get_forecast' is unavailable.")
    result = await forecast_tool.ainvoke({"city": city})
    return _extract_raw_text(result)[:800]


def extract_destination(query: str) -> str:
    prompt = f"""Extract the primary destination major city name from this travel query.
If only a country is mentioned, return its capital or main tourist hub city (e.g., "Japan" -> "Tokyo", "Thailand" -> "Bangkok").
Return ONLY the city name with no punctuation or extra words.

Query: {query}"""

    response = llm.invoke(prompt)
    return response.content.strip().splitlines()[0].strip(" .\"'")
