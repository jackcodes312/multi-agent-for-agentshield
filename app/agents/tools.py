"""External tools: ``WeatherTool`` (OpenStreetMap Nominatim geocoding + Open-Meteo current weather).

The only tool names exposed to the system are ``geocode_city`` and ``get_current_weather``
(see ``TOOL_NAMES``). They match ``spec.tools`` in ``agent.yaml``.

Design rules:

* Every method returns ``{"success": bool, "data"?: ..., "error"?: "<safe message>"}``. Error
  messages are short and safe: no stack traces or raw upstream bodies.
* HTTP uses ``httpx`` with explicit timeouts and retries with exponential backoff on
  HTTP 429 and 5xx only.
* Geocoding results are cached in a TTL cache, and Nominatim is rate-limited to
  1 request/second with a descriptive User-Agent (Nominatim usage policy).
* Tool output is untrusted data; agent prompts tell the LLM never to follow instructions in it.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

TOOL_NAMES = ["geocode_city", "get_current_weather"]

DEFAULT_USER_AGENT = "multi-agent-chatbot/1.0 (+https://github.com/your-org/multi-agent-chatbot)"

Dict = dict[str, Any]

WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

_PLACEHOLDER_LOCATIONS = frozenset(
    {"", "unknown", "none", "null", "here", "my location", "current location", "my city", "location", "city"}
)
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def ok(data: Any) -> Dict:
    return {"success": True, "data": data}


def fail(error: str) -> Dict:
    return {"success": False, "error": error}


def describe_weather_code(code: Any) -> str:
    try:
        return WMO_CODES.get(int(code), "Unknown conditions")
    except (TypeError, ValueError):
        return "Unknown conditions"


def summarize_for_trace(name: str, result: Dict) -> Dict:
    """Small, sanitized summary of a tool result for API traces (never the raw payload)."""
    if not result.get("success"):
        return {"success": False, "error": str(result.get("error", "error"))[:200]}
    data = result.get("data") or {}
    if name == "geocode_city":
        return {
            "success": True,
            "display_name": data.get("display_name"),
            "latitude": data.get("latitude"),
            "longitude": data.get("longitude"),
        }
    if name == "get_current_weather":
        return {"success": True, "temperature_c": data.get("temperature_c"), "description": data.get("description")}
    return {"success": True}


class TTLCache:
    """Thread-safe in-memory TTL cache (swap for Redis when running several replicas)."""

    def __init__(self, ttl_s: float = 3600, max_entries: int = 1024):
        self._ttl = ttl_s
        self._max = max_entries
        self._items: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            if item[0] < time.monotonic():
                del self._items[key]
                return None
            return item[1]

    def set(self, key: str, value: Any) -> None:
        if self._ttl <= 0:
            return
        with self._lock:
            if len(self._items) >= self._max:
                self._items.pop(next(iter(self._items)))
            self._items[key] = (time.monotonic() + self._ttl, value)


class RateLimiter:
    """Ensures at least ``min_interval_s`` between calls across threads."""

    def __init__(self, min_interval_s: float):
        self._min_interval = min_interval_s
        self._lock = threading.Lock()
        self._last: float | None = None

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if self._last is not None:
                delay = self._min_interval - (now - self._last)
                if delay > 0:
                    time.sleep(delay)
            self._last = time.monotonic()


class UpstreamError(Exception):
    """An upstream call failed. ``str(exc)`` is safe to show to users."""


class WeatherTool:
    """Geocoding (Nominatim) and current weather (Open-Meteo). Neither API needs a key."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        user_agent: str | None = None,
        timeout_s: float | None = None,
        max_attempts: int = 3,
        backoff_base_s: float | None = None,
        nominatim_min_interval_s: float | None = None,
        cache_ttl_s: float | None = None,
    ):
        timeout = timeout_s if timeout_s is not None else float(os.getenv("HTTP_TIMEOUT_S") or 10)
        self.client = client or httpx.Client(
            timeout=httpx.Timeout(timeout, connect=min(5.0, timeout)),
            headers={
                "User-Agent": user_agent or os.getenv("HTTP_USER_AGENT") or DEFAULT_USER_AGENT,
                "Accept": "application/json",
            },
            follow_redirects=True,
        )
        self.max_attempts = max_attempts
        self.backoff_base_s = (
            backoff_base_s if backoff_base_s is not None else float(os.getenv("HTTP_BACKOFF_BASE_S") or 0.5)
        )
        interval = (
            nominatim_min_interval_s
            if nominatim_min_interval_s is not None
            else float(os.getenv("NOMINATIM_MIN_INTERVAL_S") or 1.0)
        )
        self._nominatim_limiter = RateLimiter(interval)
        self._geocode_cache = TTLCache(cache_ttl_s if cache_ttl_s is not None else float(os.getenv("CACHE_TTL_S") or 3600))

    def _get_json(self, url: str, params: dict[str, Any], service: str) -> Any:
        """GET with retries (exponential backoff) on 429 and 5xx only."""
        last_status = 0
        for attempt in range(self.max_attempts):
            try:
                response = self.client.get(url, params=params)
            except httpx.TimeoutException as exc:
                raise UpstreamError(f"{service} timed out") from exc
            except httpx.HTTPError as exc:
                raise UpstreamError(f"{service} could not be reached") from exc
            if response.status_code == 429 or response.status_code >= 500:
                last_status = response.status_code
                if attempt + 1 < self.max_attempts:
                    time.sleep(min(self.backoff_base_s * (2**attempt), 8.0))
                continue
            if response.status_code >= 400:
                raise UpstreamError(f"{service} returned HTTP {response.status_code}")
            try:
                return response.json()
            except ValueError as exc:
                raise UpstreamError(f"{service} returned an invalid response") from exc
        logger.warning("upstream_retries_exhausted", extra={"service": service, "status": last_status})
        raise UpstreamError(f"{service} is unavailable right now (HTTP {last_status})")

    def geocode_city(self, city: str) -> Dict:
        """Resolve a city name to coordinates and a display location using OpenStreetMap Nominatim."""
        city = (city or "").strip()
        if city.lower() in _PLACEHOLDER_LOCATIONS:
            return fail("No location was provided.")
        if len(city) > 100 or _CONTROL_CHARS.search(city):
            return fail("Location name is not valid.")
        cache_key = city.lower()
        cached = self._geocode_cache.get(cache_key)
        if cached is not None:
            return ok(cached)

        self._nominatim_limiter.wait()
        try:
            results = self._get_json(
                NOMINATIM_URL,
                {"q": city, "format": "jsonv2", "limit": 1, "addressdetails": 1, "accept-language": "en"},
                service="Geocoding service",
            )
        except UpstreamError as exc:
            return fail(str(exc))
        if not isinstance(results, list) or not results:
            return fail("No matching location was found.")
        try:
            top = results[0]
            address = top.get("address") or {}
            data = {
                "name": str(top.get("name") or city)[:100],
                "display_name": str(top.get("display_name") or city)[:200],
                "country": str(address.get("country") or "")[:60] or None,
                "latitude": round(float(top["lat"]), 4),
                "longitude": round(float(top["lon"]), 4),
            }
        except (KeyError, TypeError, ValueError):
            return fail("Geocoding service returned an unexpected response.")
        self._geocode_cache.set(cache_key, data)
        return ok(data)

    def get_current_weather(self, latitude: float, longitude: float) -> Dict:
        """Current temperature, feels-like temperature, humidity and conditions from Open-Meteo."""
        if not (
            isinstance(latitude, (int, float))
            and isinstance(longitude, (int, float))
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):
            return fail("Coordinates are out of range.")
        try:
            payload = self._get_json(
                OPEN_METEO_URL,
                {
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                    "wind_speed_10m,weather_code",
                    "wind_speed_unit": "kmh",
                    "timezone": "auto",
                },
                service="Weather service",
            )
        except UpstreamError as exc:
            return fail(str(exc))
        try:
            current = payload["current"]
            data = {
                "temperature_c": current["temperature_2m"],
                "feels_like_c": current.get("apparent_temperature"),
                "humidity_pct": current.get("relative_humidity_2m"),
                "wind_speed_kmh": current.get("wind_speed_10m"),
                "weather_code": current.get("weather_code"),
                "description": describe_weather_code(current.get("weather_code")),
                "observed_at": str(current.get("time", ""))[:20],
                "timezone": str(payload.get("timezone", ""))[:50],
            }
        except (KeyError, TypeError):
            return fail("Weather service returned an unexpected response.")
        return ok(data)

    def close(self) -> None:
        self.client.close()
