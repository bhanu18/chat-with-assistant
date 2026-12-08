"""Live lookups. Search, weather, and exchange rates. No API key."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from tools.common import fail
from tools.profile import active_profile

_SEARCH_BACKENDS = ("yahoo", "duckduckgo", "wikipedia")
_SEARCH_REGION = "us-en"
_HTTP_TIMEOUT = 12
_USER_AGENT = "assistant-mcp/1.0 (local tool)"

_CURRENCY_ALIASES = {
    "DOLLAR": "USD",
    "DOLLARS": "USD",
    "BAHT": "THB",
    "EURO": "EUR",
    "EUROS": "EUR",
    "POUND": "GBP",
    "POUNDS": "GBP",
    "YEN": "JPY",
    "YUAN": "CNY",
    "RMB": "CNY",
    "WON": "KRW",
    "RUPEE": "INR",
    "RUPEES": "INR",
}

_WEATHER_CODE = {
    0: "Clear",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    80: "Light showers",
    81: "Showers",
    82: "Heavy showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Thunderstorm with heavy hail",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _http_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=_HTTP_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:240]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error: {exc.reason}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Unexpected response from the lookup service.")
    return payload


def _currency(code: str) -> str:
    letters = "".join(ch for ch in str(code).upper() if ch.isalpha())
    letters = _CURRENCY_ALIASES.get(letters, letters)
    if len(letters) != 3:
        raise ValueError(
            f"'{code}' is not a currency code. Use a 3-letter code such as USD, THB, or EUR."
        )
    return letters


def _search_rows(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError("ddgs is not installed. Run: pip install ddgs") from exc

    last_error = "No results found."
    for backend in _SEARCH_BACKENDS:
        try:
            rows = DDGS(timeout=20).text(
                query,
                region=_SEARCH_REGION,
                max_results=max_results,
                backend=backend,
            )
        except Exception as exc:
            last_error = str(exc) or last_error
            continue
        if rows:
            return rows
    raise RuntimeError(last_error)


def quote_currency(to_currency: str | None) -> str:
    """Quote currency for this turn. An explicit code wins. Otherwise the profile, else THB."""
    if to_currency is not None and str(to_currency).strip():
        return _currency(to_currency)
    profile = active_profile()
    if profile and profile.get("currency"):
        return _currency(profile["currency"])
    return "THB"


def weather_target(place: str) -> tuple[str, str, str]:
    """Place, temperature unit, and wind unit. Raises ValueError when no place is known."""
    name = " ".join(str(place or "").split())
    profile = active_profile()
    if not name:
        home = profile.get("home_place") if profile else ""
        if not home:
            raise ValueError("Ask for a city.")
        name = home
    if profile is not None and profile.get("units") == "imperial":
        return name, "fahrenheit", "mph"
    return name, "celsius", "kmh"


def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the live web. Call this for news, prices, events, people, laws,
    or anything that may have changed. Do not answer those from memory.
    Returns titles, short snippets, and links. When you use a result, cite its url.
    If ok is false, say the lookup failed and do not invent the fact.
    query: a short specific search. max_results: how many links, 1 to 5."""
    text = " ".join(str(query).split())
    if not text:
        return fail("query is empty")
    text = text[:300]
    try:
        limit = int(max_results)
    except (TypeError, ValueError):
        limit = 5
    limit = min(5, max(1, limit))

    try:
        rows = _search_rows(text, limit)
    except Exception as exc:
        return fail(str(exc), query=text)

    results = []
    for row in rows[:limit]:
        title = " ".join(str(row.get("title") or "").split())
        url = str(row.get("href") or row.get("url") or "").strip()
        snippet = " ".join(str(row.get("body") or "").split())
        if len(snippet) > 320:
            snippet = snippet[:317] + "..."
        if title or url:
            results.append({"title": title, "url": url, "snippet": snippet})
    return {
        "ok": True,
        "query": text,
        "retrieved_at": _now_iso(),
        "results": results,
    }


def get_weather(place: str = "") -> dict[str, Any]:
    """Current weather for a city or town. Call this instead of guessing the
    temperature or conditions. place: a place name, for example Bangkok.
    Leave place empty to use the user's home place. If they have none, ask which city.
    Temperature and wind follow their units: celsius and kmh, or fahrenheit and mph.
    The matched city and country are in the result. Check them before quoting.
    If ok is false, say the lookup failed and do not invent a temperature."""
    try:
        name, temp_unit, wind_unit = weather_target(place)
    except ValueError as exc:
        return fail(str(exc))

    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?name="
            + urllib.parse.quote(name)
            + "&count=4&language=en&format=json"
        )
        geo = _http_json(geo_url)
        matches = geo.get("results") or []
        if not matches:
            return fail(f"No place found for '{name}'.", place=name)
        top = matches[0]
        forecast_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": top["latitude"],
                    "longitude": top["longitude"],
                    "current": (
                        "temperature_2m,relative_humidity_2m,apparent_temperature,"
                        "weather_code,wind_speed_10m,precipitation"
                    ),
                    "temperature_unit": temp_unit,
                    "wind_speed_unit": wind_unit,
                    "precipitation_unit": "mm",
                    "timezone": "auto",
                }
            )
        )
        forecast = _http_json(forecast_url)
    except Exception as exc:
        return fail(str(exc), place=name)

    current = forecast.get("current") or {}
    code = current.get("weather_code")
    payload = {
        "ok": True,
        "place": top.get("name") or name,
        "region": top.get("admin1") or "",
        "country": top.get("country") or "",
        "timezone": forecast.get("timezone") or top.get("timezone") or "",
        "observed_at": current.get("time") or "",
        "conditions": _WEATHER_CODE.get(code, f"Code {code}"),
        "temperature": current.get("temperature_2m"),
        "temperature_unit": temp_unit,
        "feels_like": current.get("apparent_temperature"),
        "humidity_pct": current.get("relative_humidity_2m"),
        "wind": current.get("wind_speed_10m"),
        "wind_unit": wind_unit,
        "precipitation_mm": current.get("precipitation"),
        "source": "open-meteo.com",
    }
    others = []
    for item in matches[1:4]:
        label = ", ".join(
            part for part in (item.get("name"), item.get("admin1"), item.get("country")) if part
        )
        if label:
            others.append(label)
    if others:
        payload["other_matches"] = others
    return payload


def get_exchange_rate(
    from_currency: str,
    to_currency: str | None = None,
    amount: float = 1,
) -> dict[str, Any]:
    """Convert money with the latest published exchange rate. Call this for any
    currency conversion instead of using a remembered rate.
    from_currency and to_currency: 3-letter codes such as USD, EUR, THB, GBP, JPY.
    amount: how much of from_currency to convert. Defaults to 1.
    Leave to_currency empty to use the user's currency. When they have none, it is THB.
    rate_date is the European Central Bank business day the rate was published.
    It is not a live bank, card, or airport quote. Crypto is not supported.
    If ok is false, say the lookup failed and do not invent a rate."""
    try:
        source = _currency(from_currency)
        target = quote_currency(to_currency)
        value = float(amount)
    except (TypeError, ValueError) as exc:
        return fail(str(exc))
    if value < 0:
        return fail("amount must be zero or positive")

    if source == target:
        return {
            "ok": True,
            "from": source,
            "to": target,
            "amount": value,
            "rate": 1.0,
            "converted": round(value, 2),
            "rate_date": datetime.now(timezone.utc).date().isoformat(),
            "source": "identity",
            "note": "Same currency, so the rate is 1.",
        }

    url = (
        "https://api.frankfurter.app/latest?from="
        + urllib.parse.quote(source)
        + "&to="
        + urllib.parse.quote(target)
    )
    try:
        payload = _http_json(url)
        rate = float(payload["rates"][target])
    except Exception as exc:
        return fail(str(exc), **{"from": source, "to": target})

    return {
        "ok": True,
        "from": source,
        "to": target,
        "amount": value,
        "rate": round(rate, 6),
        "converted": round(value * rate, 2),
        "rate_date": payload.get("date") or "",
        "source": "European Central Bank via Frankfurter",
        "note": "Reference rate for that business day, not a live bank quote.",
    }
