"""
BreatheWise AI — Air Quality Module
====================================
Fetches live atmospheric data from Open-Meteo Air Quality API, plus a 24-hour
hourly forecast used to recommend the best outdoor-activity window.
Reverse-geocodes coordinates via Nominatim (OpenStreetMap) for human-readable
place names.

Calculates per-pollutant AQI / health indexes using:
  • US EPA AQI breakpoints for PM2.5 and PM10
  • WHO 2021 annual guidelines for NO₂, O₃, CO, SO₂

A simple in-process TTL cache (5 min) prevents redundant API calls for
the same coordinates within a short window.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AQ_URL  = "https://air-quality-api.open-meteo.com/v1/air-quality"
GEO_URL = "https://nominatim.openstreetmap.org/reverse"

CACHE_TTL_SECONDS = 300          # 5-minute cache for identical coordinates
HTTP_TIMEOUT      = 12.0         # seconds

# WHO 2021 reference values (µg/m³)
WHO_GUIDELINES = {
    "pm2_5_24h":   15,
    "pm2_5_annual": 5,
    "pm10_24h":    45,
    "pm10_annual": 15,
    "no2_1h":     200,
    "no2_24h":     25,
    "o3_8h":      100,
    "so2_24h":     40,
    "co_8h":    10_000,          # 10 mg/m³ → 10 000 µg/m³
}

# ---------------------------------------------------------------------------
# In-process TTL cache
# ---------------------------------------------------------------------------

_cache: dict[str, tuple[dict, float]] = {}


def _cache_key(lat: float, lon: float) -> str:
    return f"{lat:.3f},{lon:.3f}"


def _cache_get(key: str) -> Optional[dict]:
    if key in _cache:
        entry, ts = _cache[key]
        if time.monotonic() - ts < CACHE_TTL_SECONDS:
            logger.debug("Cache hit for %s", key)
            return entry
        del _cache[key]
    return None


def _cache_set(key: str, value: dict) -> None:
    _cache[key] = (value, time.monotonic())


# ---------------------------------------------------------------------------
# AQI / index calculation helpers
# ---------------------------------------------------------------------------

def _linear(val: float, lo: float, hi: float, ilo: int, ihi: int) -> int:
    """Piecewise-linear interpolation between AQI breakpoints."""
    return round((ihi - ilo) / (hi - lo) * (val - lo) + ilo)


def pm25_to_us_aqi(pm: Optional[float]) -> Optional[int]:
    """Convert PM2.5 concentration (µg/m³) to US EPA AQI.

    Uses the 2024 revised EPA PM2.5 AQI breakpoints.
    NOTE: This is NOT India's official CPCB AQI.
    """
    if pm is None:
        return None
    p = round(float(pm), 1)
    breakpoints = [
        (0.0,   9.0,   0,  50),
        (9.1,  35.4,  51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 125.4, 151, 200),
        (125.5, 225.4, 201, 300),
        (225.5, 325.4, 301, 500),
    ]
    for lo, hi, ilo, ihi in breakpoints:
        if lo <= p <= hi:
            return _linear(p, lo, hi, ilo, ihi)
    return 500 if p > 325.4 else 0


def pm10_to_us_aqi(pm: Optional[float]) -> Optional[int]:
    """Convert PM10 concentration (µg/m³) to US EPA AQI."""
    if pm is None:
        return None
    p = int(round(float(pm)))
    breakpoints = [
        (0,   54,   0,  50),
        (55,  154,  51, 100),
        (155, 254, 101, 150),
        (255, 354, 151, 200),
        (355, 424, 201, 300),
        (425, 604, 301, 500),
    ]
    for lo, hi, ilo, ihi in breakpoints:
        if lo <= p <= hi:
            return _linear(p, lo, hi, ilo, ihi)
    return 500 if p > 604 else 0


def _aqi_category(aqi: Optional[int]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (category_label, emoji, health_note) for a given AQI value."""
    if aqi is None:
        return None, None, None
    if aqi <= 50:
        return "Good",                           "🟢", "Air quality is satisfactory; little or no risk."
    if aqi <= 100:
        return "Moderate",                       "🟡", "Acceptable air quality; unusually sensitive people may notice mild effects."
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups", "🟠", "Sensitive groups (children, elderly, asthma/heart patients) should reduce prolonged outdoor exertion."
    if aqi <= 200:
        return "Unhealthy",                      "🔴", "Everyone may begin to experience health effects; sensitive groups should avoid outdoor exertion."
    if aqi <= 300:
        return "Very Unhealthy",                 "🟣", "Health alert: everyone may experience more serious effects. Avoid prolonged outdoor activity."
    return     "Hazardous",                      "⚫", "Emergency conditions. Entire population affected. Stay indoors with windows closed."


def _no2_level(no2: Optional[float]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Categorise NO₂ using WHO 2021 hourly guideline (200 µg/m³)."""
    if no2 is None:
        return None, None, None
    if no2 <= 40:
        return "Low",       "🟢", "Well below WHO 1-hour guideline (200 µg/m³)."
    if no2 <= 100:
        return "Moderate",  "🟡", "Elevated; approaching WHO concern levels."
    if no2 <= 200:
        return "High",      "🟠", "Near WHO 1-hour guideline. Sensitive individuals should limit outdoor exposure."
    return     "Very High", "🔴", "Exceeds WHO 1-hour guideline of 200 µg/m³. Health effects likely for sensitive groups."


def _o3_level(o3: Optional[float]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Categorise O₃ using WHO 2021 8-hour peak-season guideline (100 µg/m³)."""
    if o3 is None:
        return None, None, None
    if o3 <= 60:
        return "Low",       "🟢", "Low ozone — minimal health risk."
    if o3 <= 120:
        return "Moderate",  "🟡", "Moderate ozone; active outdoor exercise may cause mild respiratory symptoms."
    if o3 <= 180:
        return "High",      "🟠", "Elevated ozone. Reduce prolonged outdoor exertion, especially for children, elderly, and those with asthma."
    return     "Very High", "🔴", "Very high ozone. Health effects likely for the general population. Limit outdoor activities."


def _so2_level(so2: Optional[float]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Categorise SO₂ using WHO 2021 24-hour guideline (40 µg/m³)."""
    if so2 is None:
        return None, None, None
    if so2 <= 20:
        return "Low",       "🟢", "SO₂ well below WHO guideline."
    if so2 <= 40:
        return "Moderate",  "🟡", "Approaching WHO 24-hour guideline (40 µg/m³)."
    if so2 <= 125:
        return "High",      "🟠", "Exceeds WHO guideline. People with asthma or heart disease should reduce outdoor exposure."
    return     "Very High", "🔴", "Very high SO₂. Avoid outdoor activity. Industrial pollution likely."


def _co_level(co: Optional[float]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Categorise CO (µg/m³). WHO 8-hour guideline: 10 000 µg/m³ (10 mg/m³)."""
    if co is None:
        return None, None, None
    if co <= 4_000:
        return "Low",       "🟢", "CO well below WHO 8-hour guideline."
    if co <= 10_000:
        return "Moderate",  "🟡", "Approaching WHO 8-hour guideline (10 000 µg/m³)."
    return     "High",      "🔴", "Exceeds WHO CO guideline. Avoid heavy outdoor exertion near traffic."


# ---------------------------------------------------------------------------
# Forecast helper: find best outdoor-activity window in next 24 h
# ---------------------------------------------------------------------------

def _find_best_outdoor_window(
    times: list[str],
    pm25_vals: list[Optional[float]],
    o3_vals:   list[Optional[float]],
) -> Optional[dict]:
    """Return the best 2-hour window for outdoor activity in the next 24 hours.

    Scoring: lower AQI is better; morning hours (05-09) get a bonus
    so they are preferred over equivalent afternoon values.

    Returns a dict with 'time' (ISO string), 'pm25_aqi', 'o3_level', and
    'display_time' (HH:MM), or None if no suitable window found.
    """
    candidates: list[tuple[int, str, int, Optional[float]]] = []

    for t, pm, o3 in zip(times, pm25_vals, o3_vals):
        aqi = pm25_to_us_aqi(pm)
        if aqi is None:
            continue
        # Ozone penalty: add 20 to score if O₃ > 100
        o3_penalty = 20 if (o3 is not None and o3 > 100) else 0
        # Morning bonus
        try:
            hour = int(t[11:13])
        except (IndexError, ValueError):
            hour = 12
        morning_bonus = 15 if 5 <= hour <= 9 else 0
        score = aqi + o3_penalty - morning_bonus
        candidates.append((score, t, aqi, o3))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    best_score, best_time, best_aqi, best_o3 = candidates[0]

    # Only suggest if AQI ≤ 150 (at least passable for most people)
    if best_aqi > 150:
        return None

    try:
        display = best_time[11:16]  # "HH:MM"
    except IndexError:
        display = best_time

    o3_cat, o3_emoji, _ = _o3_level(best_o3)

    return {
        "time":         best_time,
        "display_time": display,
        "pm25_aqi":     best_aqi,
        "pm25_category": _aqi_category(best_aqi)[0],
        "o3_level":     o3_cat,
        "o3_emoji":     o3_emoji,
    }


# ---------------------------------------------------------------------------
# Reverse geocoding  (Nominatim — free, no API key needed)
# ---------------------------------------------------------------------------

async def reverse_geocode(lat: float, lon: float) -> dict:
    """Return a structured place dictionary for the given coordinates.

    Uses the Nominatim (OpenStreetMap) reverse-geocoding API.
    Returns an empty dict on failure — callers must handle the missing data.
    """
    headers = {"User-Agent": "BreatheWise-AI/2.0 (education project; github.com/manideep997/breathewise-ai)"}
    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            resp = await client.get(
                GEO_URL,
                params={"lat": lat, "lon": lon, "format": "json", "zoom": 14},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()

        addr = data.get("address", {})
        parts = [
            addr.get("suburb") or addr.get("village") or addr.get("town") or addr.get("city_district"),
            addr.get("city") or addr.get("municipality") or addr.get("county"),
            addr.get("state_district") or addr.get("state"),
            addr.get("country"),
        ]
        readable = ", ".join(p for p in parts if p)

        return {
            "display_name":  data.get("display_name", ""),
            "readable_name": readable or data.get("display_name", ""),
            "suburb":        addr.get("suburb") or addr.get("village") or addr.get("neighbourhood", ""),
            "city":          addr.get("city") or addr.get("municipality") or addr.get("town", ""),
            "district":      addr.get("state_district") or addr.get("county", ""),
            "state":         addr.get("state", ""),
            "country":       addr.get("country", ""),
            "country_code":  addr.get("country_code", "").upper(),
        }
    except Exception as exc:
        logger.warning("Reverse geocoding failed for (%.4f, %.4f): %s", lat, lon, exc)
        return {}


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------

async def fetch_air_quality(latitude: float, longitude: float) -> dict:
    """Fetch live air quality data plus a 24-hour hourly forecast.

    Returns a rich dict containing:
      - Raw concentrations (PM2.5, PM10, NO₂, O₃, SO₂, CO)
      - US EPA AQI estimates per pollutant
      - WHO-based health categories and notes
      - Overall AQI (worst of PM2.5 and PM10 AQI)
      - 24-hour forecast summary + best outdoor-activity window
      - Reverse-geocoded place information
      - WHO reference guidelines (for transparency)
    """
    cache_key = _cache_key(latitude, longitude)
    cached = _cache_get(cache_key)
    if cached:
        return cached

    params = {
        "latitude":     latitude,
        "longitude":    longitude,
        "current":      "pm2_5,pm10,nitrogen_dioxide,ozone,carbon_monoxide,sulphur_dioxide,dust,uv_index",
        "hourly":       "pm2_5,ozone",
        "forecast_days": 1,
        "timezone":     "auto",
    }

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        aq_resp = await client.get(AQ_URL, params=params)
        aq_resp.raise_for_status()

    payload = aq_resp.json()
    current = payload.get("current", {})

    # ── Raw pollutant values ──────────────────────────────────────────────
    pm25 = current.get("pm2_5")
    pm10 = current.get("pm10")
    no2  = current.get("nitrogen_dioxide")
    o3   = current.get("ozone")
    so2  = current.get("sulphur_dioxide")
    co   = current.get("carbon_monoxide")
    dust = current.get("dust")
    uvi  = current.get("uv_index")

    # ── Per-pollutant indexes ─────────────────────────────────────────────
    pm25_aqi                        = pm25_to_us_aqi(pm25)
    pm10_aqi                        = pm10_to_us_aqi(pm10)
    pm25_cat, pm25_emoji, pm25_note = _aqi_category(pm25_aqi)
    pm10_cat, pm10_emoji, pm10_note = _aqi_category(pm10_aqi)
    no2_cat,  no2_emoji,  no2_note  = _no2_level(no2)
    o3_cat,   o3_emoji,   o3_note   = _o3_level(o3)
    so2_cat,  so2_emoji,  so2_note  = _so2_level(so2)
    co_cat,   co_emoji,   co_note   = _co_level(co)

    # ── Overall AQI = worst of PM2.5 and PM10 AQI ────────────────────────
    candidates = [v for v in [pm25_aqi, pm10_aqi] if v is not None]
    overall_aqi = max(candidates) if candidates else None
    overall_cat, overall_emoji, overall_note = _aqi_category(overall_aqi)

    # ── Reverse geocode ───────────────────────────────────────────────────
    geo = await reverse_geocode(latitude, longitude)

    # ── 24-hour forecast + best outdoor window ────────────────────────────
    hourly     = payload.get("hourly", {})
    h_times    = hourly.get("time", [])
    h_pm25     = hourly.get("pm2_5", [])
    h_o3       = hourly.get("ozone", [])
    best_window = _find_best_outdoor_window(h_times, h_pm25, h_o3)

    # Forecast summary: next 6 hours AQI trend
    forecast_6h: list[dict] = []
    for t, pm, oz in zip(h_times[:6], h_pm25[:6], h_o3[:6]):
        a = pm25_to_us_aqi(pm)
        cat, emoji, _ = _aqi_category(a)
        forecast_6h.append({"time": t, "pm25": pm, "aqi": a, "category": cat, "emoji": emoji})

    result: dict = {
        # ── Provenance ────────────────────────────────────────────────────
        "source":    "Open-Meteo Air Quality API (atmospheric model)",
        "latitude":  payload.get("latitude", latitude),
        "longitude": payload.get("longitude", longitude),
        "place":     geo,
        "timestamp": current.get("time"),

        # ── Raw concentrations (µg/m³) ────────────────────────────────────
        "pm2_5":            pm25,
        "pm10":             pm10,
        "nitrogen_dioxide": no2,
        "ozone":            o3,
        "sulphur_dioxide":  so2,
        "carbon_monoxide":  co,
        "dust":             dust,
        "uv_index":         uvi,

        # ── PM2.5 AQI ─────────────────────────────────────────────────────
        "pm25_us_aqi_estimate": pm25_aqi,
        "pm25_category":        pm25_cat,
        "pm25_emoji":           pm25_emoji,
        "pm25_health_note":     pm25_note,

        # ── PM10 AQI ──────────────────────────────────────────────────────
        "pm10_us_aqi_estimate": pm10_aqi,
        "pm10_category":        pm10_cat,
        "pm10_emoji":           pm10_emoji,
        "pm10_health_note":     pm10_note,

        # ── NO₂ ───────────────────────────────────────────────────────────
        "no2_category":   no2_cat,
        "no2_emoji":      no2_emoji,
        "no2_health_note": no2_note,

        # ── O₃ ────────────────────────────────────────────────────────────
        "o3_category":   o3_cat,
        "o3_emoji":      o3_emoji,
        "o3_health_note": o3_note,

        # ── SO₂ ───────────────────────────────────────────────────────────
        "so2_category":   so2_cat,
        "so2_emoji":      so2_emoji,
        "so2_health_note": so2_note,

        # ── CO ────────────────────────────────────────────────────────────
        "co_category":   co_cat,
        "co_emoji":      co_emoji,
        "co_health_note": co_note,

        # ── Overall AQI ───────────────────────────────────────────────────
        "overall_aqi_estimate": overall_aqi,
        "overall_category":     overall_cat,
        "overall_emoji":        overall_emoji,
        "overall_health_note":  overall_note,

        # ── Forecast ──────────────────────────────────────────────────────
        "best_outdoor_window": best_window,   # None if no suitable window
        "forecast_6h":         forecast_6h,   # list of {time, pm25, aqi, category, emoji}

        # ── WHO reference guidelines ──────────────────────────────────────
        "who_guidelines": WHO_GUIDELINES,

        # ── Transparency disclaimer ───────────────────────────────────────
        "note": (
            "PM2.5 and PM10 AQI values use the US EPA breakpoint method — "
            "this is NOT India's official CPCB AQI. Data comes from Open-Meteo's "
            "atmospheric model (grid estimates) and may differ from street-level readings."
        ),
    }

    _cache_set(cache_key, result)
    return result
