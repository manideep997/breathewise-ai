"""
BreatheWise AI — Air Quality Module
Fetches data from Open-Meteo + reverse-geocodes coordinates.
Calculates per-pollutant indexes and health categories.
"""

import httpx

AQ_URL  = "https://air-quality-api.open-meteo.com/v1/air-quality"
GEO_URL = "https://nominatim.openstreetmap.org/reverse"

# ---------------------------------------------------------------------------
# Index / AQI calculation helpers
# ---------------------------------------------------------------------------

def _linear(val, lo, hi, ilo, ihi):
    return round((ihi - ilo) / (hi - lo) * (val - lo) + ilo)


def pm25_to_us_aqi(pm):
    """US EPA PM2.5 AQI (demonstration only — not CPCB India AQI)."""
    if pm is None:
        return None
    p = round(float(pm), 1)
    breakpoints = [
        (0.0,   9.0,   0,  50),
        (9.1,  35.4,  51, 100),
        (35.5, 55.4, 101, 150),
        (55.5,125.4, 151, 200),
        (125.5,225.4,201, 300),
        (225.5,325.4,301, 500),
    ]
    for lo, hi, ilo, ihi in breakpoints:
        if lo <= p <= hi:
            return _linear(p, lo, hi, ilo, ihi)
    return 500 if p > 325.4 else 0


def pm10_to_us_aqi(pm):
    """US EPA PM10 AQI."""
    if pm is None:
        return None
    p = round(float(pm), 0)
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


def _aqi_category(aqi):
    """Return (category_label, emoji, health_note) for a given AQI value."""
    if aqi is None:
        return None, None, None
    if aqi <= 50:
        return "Good", "🟢", "Air quality is satisfactory; little or no risk."
    if aqi <= 100:
        return "Moderate", "🟡", "Acceptable; unusually sensitive people may be affected."
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups", "🟠", "Sensitive groups (children, elderly, those with lung/heart conditions) should reduce prolonged outdoor exertion."
    if aqi <= 200:
        return "Unhealthy", "🔴", "Everyone may begin to experience health effects. Sensitive groups should avoid outdoor exertion."
    if aqi <= 300:
        return "Very Unhealthy", "🟣", "Health alert: everyone may experience more serious effects. Avoid prolonged outdoor activity."
    return "Hazardous", "⚫", "Emergency conditions. Entire population is likely to be affected. Stay indoors."


def no2_level(no2):
    """
    WHO 2021 guideline: 24h = 25 µg/m³, 1h = 200 µg/m³.
    Returns descriptive category for the hourly value.
    """
    if no2 is None:
        return None, None, None
    if no2 <= 40:
        return "Low", "🟢", "Well below WHO 1-hour guideline (200 µg/m³)."
    if no2 <= 100:
        return "Moderate", "🟡", "Elevated — approaching WHO concern levels."
    if no2 <= 200:
        return "High", "🟠", "Near or at WHO 1-hour guideline. Sensitive individuals should limit outdoor exposure."
    return "Very High", "🔴", "Exceeds WHO 1-hour guideline of 200 µg/m³. Health effects likely for sensitive groups."


def o3_level(o3):
    """
    WHO 2021 guideline: peak season daily max 8h average = 100 µg/m³.
    Open-Meteo reports instantaneous µg/m³.
    """
    if o3 is None:
        return None, None, None
    if o3 <= 60:
        return "Low", "🟢", "Low ozone — minimal health risk."
    if o3 <= 120:
        return "Moderate", "🟡", "Moderate ozone. Active outdoor exercise may cause mild respiratory symptoms in sensitive individuals."
    if o3 <= 180:
        return "High", "🟠", "Elevated ozone. Reduce prolonged outdoor exertion, especially for children, the elderly and those with asthma."
    return "Very High", "🔴", "Very high ozone. Health effects likely for the general population. Limit outdoor activities."


# ---------------------------------------------------------------------------
# Reverse geocoding  (Nominatim — free, no API key)
# ---------------------------------------------------------------------------

async def reverse_geocode(lat: float, lon: float) -> dict:
    """Return place details for the given coordinates."""
    headers = {"User-Agent": "BreatheWise-AI/1.0 (education project)"}
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            r = await client.get(
                GEO_URL,
                params={"lat": lat, "lon": lon, "format": "json", "zoom": 14},
                headers=headers,
            )
            r.raise_for_status()
            data = r.json()
        addr = data.get("address", {})
        # Build a human-readable name from most specific to least
        parts = [
            addr.get("suburb") or addr.get("village") or addr.get("town") or addr.get("city_district"),
            addr.get("city") or addr.get("municipality") or addr.get("county"),
            addr.get("state_district") or addr.get("state"),
            addr.get("country"),
        ]
        readable = ", ".join(p for p in parts if p)
        return {
            "display_name": data.get("display_name", ""),
            "readable_name": readable or data.get("display_name", ""),
            "suburb":        addr.get("suburb") or addr.get("village") or addr.get("neighbourhood", ""),
            "city":          addr.get("city") or addr.get("municipality") or addr.get("town", ""),
            "district":      addr.get("state_district") or addr.get("county", ""),
            "state":         addr.get("state", ""),
            "country":       addr.get("country", ""),
            "country_code":  addr.get("country_code", "").upper(),
        }
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Main fetch function
# ---------------------------------------------------------------------------

async def fetch_air_quality(latitude: float, longitude: float) -> dict:
    params = {
        "latitude":  latitude,
        "longitude": longitude,
        "current":   "pm2_5,pm10,nitrogen_dioxide,ozone",
        "timezone":  "auto",
    }

    # Fetch AQ data and reverse geocode in parallel
    async with httpx.AsyncClient(timeout=12) as client:
        aq_resp   = await client.get(AQ_URL, params=params)
        aq_resp.raise_for_status()

    payload = aq_resp.json()
    current = payload.get("current", {})

    pm25 = current.get("pm2_5")
    pm10 = current.get("pm10")
    no2  = current.get("nitrogen_dioxide")
    o3   = current.get("ozone")

    # Calculate indexes
    pm25_aqi                   = pm25_to_us_aqi(pm25)
    pm10_aqi                   = pm10_to_us_aqi(pm10)
    pm25_cat, pm25_emoji, pm25_note = _aqi_category(pm25_aqi)
    pm10_cat, pm10_emoji, pm10_note = _aqi_category(pm10_aqi)
    no2_cat,  no2_emoji,  no2_note  = no2_level(no2)
    o3_cat,   o3_emoji,   o3_note   = o3_level(o3)

    # Overall AQI = worst of PM2.5 AQI and PM10 AQI (most common approach)
    overall_aqi = None
    if pm25_aqi is not None or pm10_aqi is not None:
        overall_aqi = max(v for v in [pm25_aqi, pm10_aqi] if v is not None)
    overall_cat, overall_emoji, overall_note = _aqi_category(overall_aqi)

    # Reverse geocode
    geo = await reverse_geocode(latitude, longitude)

    return {
        # Source & location
        "source":           "Open-Meteo Air Quality API",
        "latitude":         payload.get("latitude", latitude),
        "longitude":        payload.get("longitude", longitude),
        "place":            geo,  # full geocoded place info
        "timestamp":        current.get("time"),

        # Raw concentrations
        "pm2_5":            pm25,
        "pm10":             pm10,
        "nitrogen_dioxide": no2,
        "ozone":            o3,

        # Indexes & categories
        "pm25_us_aqi_estimate":   pm25_aqi,
        "pm25_category":          pm25_cat,
        "pm25_emoji":             pm25_emoji,
        "pm25_health_note":       pm25_note,
        "pm10_us_aqi_estimate":   pm10_aqi,
        "pm10_category":          pm10_cat,
        "pm10_emoji":             pm10_emoji,
        "pm10_health_note":       pm10_note,
        "no2_category":           no2_cat,
        "no2_emoji":              no2_emoji,
        "no2_health_note":        no2_note,
        "o3_category":            o3_cat,
        "o3_emoji":               o3_emoji,
        "o3_health_note":         o3_note,
        "overall_aqi_estimate":   overall_aqi,
        "overall_category":       overall_cat,
        "overall_emoji":          overall_emoji,
        "overall_health_note":    overall_note,

        # WHO reference values (for transparency)
        "who_guidelines": {
            "pm2_5_24h_ugm3":    15,
            "pm2_5_annual_ugm3":  5,
            "pm10_24h_ugm3":     45,
            "no2_1h_ugm3":      200,
            "no2_24h_ugm3":      25,
            "o3_8h_ugm3":       100,
        },

        # Disclaimer
        "note": (
            "PM2.5 and PM10 AQI values use the US EPA breakpoint method for demonstration only — "
            "this is NOT India's official CPCB AQI. Data comes from Open-Meteo's model/grid "
            "estimates and may not reflect precise street-level conditions."
        ),
    }
