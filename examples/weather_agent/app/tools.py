"""Weather tool definitions for the Weather Agent."""

import httpx
from app.config import settings

# Tool schema for Anthropic tool calling
WEATHER_TOOLS = [
    {
        "name": "get_current_weather",
        "description": "Get current weather conditions for a city. Returns temperature, conditions, humidity, and wind speed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name (e.g., 'Tokyo', 'New York', 'London')"
                },
                "units": {
                    "type": "string",
                    "enum": ["metric", "imperial"],
                    "description": "Temperature units: 'metric' for Celsius, 'imperial' for Fahrenheit. Defaults to metric."
                }
            },
            "required": ["city"]
        }
    }
]


async def get_current_weather(city: str, units: str = "metric") -> dict:
    """
    Call OpenWeatherMap API to get current weather for a city.

    Args:
        city: City name to get weather for
        units: 'metric' for Celsius, 'imperial' for Fahrenheit

    Returns:
        dict with weather data or error message
    """
    api_key = settings.openweathermap_api_key

    if not api_key or api_key == "your-api-key-here":
        # Return mock data if no API key configured
        return {
            "city": city,
            "country": "MOCK",
            "temperature": 22.0,
            "feels_like": 21.0,
            "temp_unit": "C" if units == "metric" else "F",
            "conditions": "partly cloudy (mock data - no API key)",
            "humidity": 65,
            "wind_speed": 5.5,
            "speed_unit": "m/s" if units == "metric" else "mph",
            "note": "This is mock data. Set OPENWEATHERMAP_API_KEY for real weather."
        }

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": api_key,
        "units": units,
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, params=params, timeout=10.0)

            if response.status_code == 404:
                return {"error": f"City '{city}' not found"}

            if response.status_code == 401:
                return {"error": "Invalid API key"}

            response.raise_for_status()
            data = response.json()

            # Extract relevant weather info
            temp_unit = "C" if units == "metric" else "F"
            speed_unit = "m/s" if units == "metric" else "mph"

            return {
                "city": data.get("name", city),
                "country": data.get("sys", {}).get("country", ""),
                "temperature": data["main"]["temp"],
                "feels_like": data["main"]["feels_like"],
                "temp_unit": temp_unit,
                "conditions": data["weather"][0]["description"] if data.get("weather") else "unknown",
                "humidity": data["main"]["humidity"],
                "wind_speed": data["wind"]["speed"],
                "speed_unit": speed_unit,
            }

    except httpx.TimeoutException:
        return {"error": "Request timed out"}
    except httpx.HTTPStatusError as e:
        return {"error": f"HTTP error: {e.response.status_code}"}
    except Exception as e:
        return {"error": f"Failed to fetch weather: {str(e)}"}
