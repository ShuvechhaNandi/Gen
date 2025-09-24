import requests
import os
from dotenv import load_dotenv
from gen_ai_hub.orchestration.models.tools import FunctionTool

# Load environment variables
load_dotenv()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")


def fetch_weather(city: str) -> dict:
    """Fetch raw weather data from OpenWeatherMap API."""
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
    try:
        response = requests.get(url)
        if response.status_code != 200:
            return {"error": response.text}
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def get_weather(location: str) -> str:
    """
    Returns a human-readable weather report for the given city.

    Args:
        location (str): City name, e.g., "Paris"

    Returns:
        str: Weather description, temperature, humidity, wind speed
    """
    city = location.strip()
    if not city:
        return "No city provided."

    data = fetch_weather(city)
    if "error" in data:
        return f"Weather API error: {data['error']}"

    weather_desc = data['weather'][0]['description']
    temp = data['main']['temp']
    humidity = data['main']['humidity']
    wind = data['wind']['speed']

    return f"Weather in {city}: {weather_desc}, Temp: {temp}°C, Humidity: {humidity}%, Wind: {wind} m/s"
