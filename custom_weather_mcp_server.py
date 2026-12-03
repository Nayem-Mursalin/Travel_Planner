import os
import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Weather MCP Server")

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")


@mcp.tool()
def get_current_weather(city: str):
    if not OPENWEATHER_API_KEY:
        return {"error": "OPENWEATHER_API_KEY is missing."}

    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"},
            timeout=15,
        )
        data = response.json()
    except (requests.RequestException, ValueError) as e:
        return {"error": f"Weather request failed: {str(e)}"}

    if response.status_code != 200:
        return data

    return {
        "city": data.get("name", city),
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"],
    }


@mcp.tool()
def get_forecast(city: str):
    if not OPENWEATHER_API_KEY:
        return {"error": "OPENWEATHER_API_KEY is missing."}

    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/forecast",
            params={"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"},
            timeout=15,
        )
        data = response.json()
    except (requests.RequestException, ValueError) as e:
        return {"error": f"Forecast request failed: {str(e)}"}

    if response.status_code != 200 or "list" not in data:
        return data

    forecast = []
    for item in data["list"][:5]:
        forecast.append(
            {
                "datetime": item["dt_txt"],
                "temperature": item["main"]["temp"],
                "weather": item["weather"][0]["description"],
            }
        )

    return {"city": city, "forecast": forecast}


if __name__ == "__main__":
    mcp.run()
