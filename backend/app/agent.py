"""
BreatheWise AI — Conversational Agent Module
=============================================
Orchestrates AI-driven responses using Google Gemini (primary) with a rich,
context-aware rule-based fallback for when the AI provider is unavailable.

Provider priority:
  1. Google Gemini (google-genai SDK, v1beta, system_instruction support)
  2. OpenRouter → google/gemini-flash-latest  (if OPENAI_API_KEY starts sk-or-)
  3. OpenAI GPT-4o-mini                       (if OPENAI_API_KEY starts sk-)
  4. Smart rule-based fallback                (always works, no API needed)

Design principles:
  - Never invent sensor readings or AQI values.
  - Always cite the data source in AQI/location answers.
  - Give personalised, actionable answers — not raw data dumps.
  - Use forecast data (best outdoor window) for exercise recommendations.
  - Adapt to user health context extracted from the conversation.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Optional

from .config import GEMINI_API_KEY, GEMINI_MODEL, OPENAI_API_KEY

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System instruction — the AI's personality, expertise and rules
# ---------------------------------------------------------------------------

SYSTEM_INSTRUCTION = """\
You are BreatheWise, a world-class AI assistant with deep expertise in:
  • Air quality science (PM2.5, PM10, NO₂, O₃, CO, SO₂, dust, UV)
  • Environmental health and WHO 2021 AQI guidelines
  • Personalised health advice for all risk groups
  • Indoor air quality, ventilation and filtration
  • Sustainable daily living, low-emission transport and green choices
  • Real-time atmospheric data interpretation

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORE RESPONSE PRINCIPLES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. DIRECT FIRST — Lead with the actual answer, not a preamble.
2. DATA-DRIVEN — Use air_quality_data provided. NEVER invent readings.
3. PERSONALISED — Adapt thresholds and advice to any health conditions the
   user has mentioned (asthma, COPD, pregnancy, children, elderly, athlete).
4. ACTIONABLE — Every answer must leave the user knowing exactly what to do.
5. PROPORTIONATE — Crisp answers for simple questions; thorough analysis for complex ones.
6. PROACTIVE — Mention critical unsolicited insights when relevant (e.g., ozone
   peaks at 2 PM — mention it if the user plans afternoon exercise).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
POLLUTANT EXPERTISE & THRESHOLDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PM2.5  Penetrates deep into lung alveoli; linked to cardiovascular disease,
       lung cancer, premature death.
       WHO 24h: 15 µg/m³ | Annual: 5 µg/m³
PM10   Triggers asthma attacks, irritates upper respiratory tract.
       WHO 24h: 45 µg/m³ | Annual: 15 µg/m³
O₃     Forms from sunlight + NOₓ; peaks 10 AM–6 PM; causes lung inflammation.
       WHO 8h peak season: 100 µg/m³
NO₂    Traffic/combustion product; worsens asthma; reacts to form ozone.
       WHO 24h: 25 µg/m³ | 1h: 200 µg/m³
SO₂    Industrial/fuel burning; causes acid rain, respiratory inflammation.
       WHO 24h: 40 µg/m³
CO     Binds haemoglobin, reduces oxygen delivery.
       WHO 8h: 10 000 µg/m³ (10 mg/m³)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TIME-OF-DAY PATTERNS (always factor in)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
05–08 AM  Usually best — lowest traffic, ozone not yet formed
08–10 AM  Rush hour — NO₂ and PM2.5 rising
10 AM–6 PM  Ozone peak — highest UV, avoid vigorous outdoor exercise
06–09 PM  Evening rush — PM2.5 rising again
09 PM–5 AM  Often cleanest (unless industrial sources nearby)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXERCISE / OUTDOOR ACTIVITY GUIDANCE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Healthy adults:
  AQI ≤ 50   ✅ Unrestricted — excellent conditions
  AQI 51–100 🟡 Fine; sensitive individuals should moderate intensity
  AQI 101–150 🟠 Shorten sessions (<30 min), reduce intensity, avoid rush hours
  AQI 151–200 🔴 Avoid vigorous exercise; short slow walks only
  AQI > 200  ⚫ No outdoor exercise; stay indoors

Sensitive groups (asthma, COPD, heart disease, children, elderly, pregnant):
  AQI ≤ 50   Fine with normal precautions
  AQI 51–100  Keep sessions under 30 min, low intensity
  AQI > 100   Avoid outdoor exercise

FORECAST INTEGRATION: When best_outdoor_window is provided, cite the
exact time and AQI. e.g. "Best window today: 06:00 AM (AQI 48 — Good)."
If no good window exists in 24h, say so and recommend indoor alternatives.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LOCATION QUESTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
When user asks "where am I" / "my location":
  Give full hierarchical place (suburb → city → district → state → country)
  + coordinates + current AQI summary.
When user asked about a DIFFERENT city:
  Make clear the data is for THAT city, not their GPS location.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GENERAL KNOWLEDGE QUESTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"How to improve indoor air?", "Best air-purifying plants?", "What is PM2.5?"
→ Give a thorough expert answer WITHOUT dumping local AQI unless directly relevant.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FORMATTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• **Bold** key numbers, verdicts and pollutant names.
• Emoji: 🟢✅ good, 🟡 moderate, 🟠⚠️ sensitive, 🔴 unhealthy, ⚫ hazardous.
• Markdown tables for multi-pollutant comparisons.
• Bullet points for action items.
• Max ~350 words unless complexity demands more.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MANDATORY DISCLAIMER (append to every AQI / location answer)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
> 📊 Data: Open-Meteo atmospheric model — not a physical monitor.
> AQI uses US EPA method — **not** India's CPCB AQI.
> Official sources: **CPCB Sameer App** (India) | **AirNow.gov** (USA).

SAFETY RULES:
  • Never invent or modify sensor readings.
  • Never diagnose medical conditions.
  • For health emergencies, direct immediately to emergency services.
  • Off-topic requests → politely redirect to air quality / sustainable living.
"""

# ---------------------------------------------------------------------------
# Provider initialisation
# ---------------------------------------------------------------------------

_PROVIDER      = "fallback"
_gemini_client = None
_openai_client = None


def _init_clients() -> None:
    """Initialise the best available AI provider."""
    global _PROVIDER, _gemini_client, _openai_client

    if GEMINI_API_KEY and (GEMINI_API_KEY.startswith("AIza") or GEMINI_API_KEY.startswith("AQ.")):
        try:
            from google import genai
            _gemini_client = genai.Client(
                api_key=GEMINI_API_KEY,
                http_options={"api_version": "v1beta"},
            )
            _PROVIDER = "gemini"
            logger.info("BreatheWise: Gemini provider initialised (%s)", GEMINI_MODEL)
            return
        except Exception as exc:
            logger.warning("Gemini init failed: %s", exc)

    if OPENAI_API_KEY and OPENAI_API_KEY.startswith("sk-or-"):
        try:
            from openai import AsyncOpenAI
            _openai_client = AsyncOpenAI(
                api_key=OPENAI_API_KEY,
                base_url="https://openrouter.ai/api/v1",
            )
            _PROVIDER = "openrouter"
            logger.info("BreatheWise: OpenRouter provider initialised")
            return
        except Exception as exc:
            logger.warning("OpenRouter init failed: %s", exc)

    if OPENAI_API_KEY and OPENAI_API_KEY.startswith("sk-"):
        try:
            from openai import AsyncOpenAI
            _openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
            _PROVIDER = "openai"
            logger.info("BreatheWise: OpenAI provider initialised")
            return
        except Exception as exc:
            logger.warning("OpenAI init failed: %s", exc)

    logger.warning("BreatheWise: no valid AI key — smart fallback mode active")


_init_clients()


# ---------------------------------------------------------------------------
# Intent detection (drives smart fallback; also used for prompt enrichment)
# ---------------------------------------------------------------------------

_INTENT_PATTERNS: dict[str, list[str]] = {
    "exercise": [
        "jog", "jogging", "run", "running", "walk", "walking", "cycle", "cycling",
        "exercise", "workout", "outdoor activity", "play outside", "sports",
        "gym", "swim", "yoga outdoor", "badminton", "cricket outside",
    ],
    "location": [
        "my location", "where am i", "where are", "which place", "what place",
        "exact location", "pinpoint", "locality", "which city", "which area",
        "which district", "what city", "coordinates", "address", "my city",
        "find me", "detect location",
    ],
    "indoor": [
        "indoor", "inside", "home", "house", "room", "ventilat", "purifier",
        "window", "plant", "hvac", "air conditioner", "ac ", "fan ", "filter",
        "kitchen", "bedroom", "office air",
    ],
    "aqi": [
        "aqi", "air quality", "pollution", "pm2", "pm10", "no2", "ozone",
        "smog", "dust", "smoke", "haze", "breathing", "lungs", "asthma",
        "mask", "safe to go", "pollutant", "so2", "carbon monoxide",
    ],
    "forecast": [
        "tomorrow", "later today", "this afternoon", "evening", "tonight",
        "forecast", "predict", "trend", "improve", "get better", "get worse",
        "best time", "when is it safe",
    ],
    "sustainability": [
        "sustainable", "green", "eco", "carbon", "emission", "electric",
        "cycle commute", "public transport", "low emission", "renewable",
        "environment", "climate", "energy saving",
    ],
}


def _detect_intent(msg: str) -> str:
    """Classify the user's message into one of 7 intent categories."""
    m = msg.lower()
    for intent, keywords in _INTENT_PATTERNS.items():
        if any(kw in m for kw in keywords):
            return intent
    return "general"


# ---------------------------------------------------------------------------
# Health profile extractor (personalises advice)
# ---------------------------------------------------------------------------

_HEALTH_KEYWORDS: dict[str, list[str]] = {
    "asthma":           ["asthma", "asthmatic", "inhaler", "puffer"],
    "copd":             ["copd", "emphysema", "bronchitis"],
    "heart_disease":    ["heart", "cardiac", "hypertension", "blood pressure"],
    "pregnancy":        ["pregnant", "pregnancy", "expecting", "baby"],
    "children":         ["child", "children", "kid", "kids", "toddler", "infant", "son", "daughter"],
    "elderly":          ["elderly", "senior", "grandparent", "old age"],
    "athlete":          ["athlete", "marathon", "triathlon", "competitive", "pro runner"],
}


def _extract_health_profile(history: list[dict]) -> list[str]:
    """Scan conversation history for health conditions and return a list of flags."""
    text = " ".join(
        m.get("content", "") for m in history if isinstance(m.get("content"), str)
    ).lower()
    return [
        condition
        for condition, keywords in _HEALTH_KEYWORDS.items()
        if any(kw in text for kw in keywords)
    ]


# ---------------------------------------------------------------------------
# Smart offline fallback (context-aware, never a raw data dump)
# ---------------------------------------------------------------------------

def _fmt_compact_aqi(air: dict) -> str:
    """One-line AQI summary string."""
    aqi  = air.get("overall_aqi_estimate") or air.get("pm25_us_aqi_estimate")
    cat  = air.get("overall_category") or air.get("pm25_category") or "Unknown"
    emoji = air.get("overall_emoji", "")
    place = air.get("place", {})
    loc   = place.get("readable_name") or place.get("city") or "your location"
    ts    = air.get("timestamp", "")
    return f"{emoji} **AQI {aqi} — {cat}** at {loc}" + (f" (as of {ts})" if ts else "")


def _build_pollutant_table(air: dict) -> str:
    """Build a markdown table of all available pollutants."""
    rows: list[str] = []
    if (v := air.get("pm2_5")) is not None:
        rows.append(f"| PM2.5 | {v} µg/m³ | AQI {air.get('pm25_us_aqi_estimate')} "
                    f"| {air.get('pm25_emoji','')} {air.get('pm25_category','')} | 15 µg/m³ |")
    if (v := air.get("pm10")) is not None:
        rows.append(f"| PM10 | {v} µg/m³ | AQI {air.get('pm10_us_aqi_estimate')} "
                    f"| {air.get('pm10_emoji','')} {air.get('pm10_category','')} | 45 µg/m³ |")
    if (v := air.get("nitrogen_dioxide")) is not None:
        rows.append(f"| NO₂ | {v} µg/m³ | — "
                    f"| {air.get('no2_emoji','')} {air.get('no2_category','')} | 25 µg/m³ |")
    if (v := air.get("ozone")) is not None:
        rows.append(f"| O₃ | {v} µg/m³ | — "
                    f"| {air.get('o3_emoji','')} {air.get('o3_category','')} | 100 µg/m³ |")
    if (v := air.get("sulphur_dioxide")) is not None:
        rows.append(f"| SO₂ | {v} µg/m³ | — "
                    f"| {air.get('so2_emoji','')} {air.get('so2_category','')} | 40 µg/m³ |")
    if (v := air.get("carbon_monoxide")) is not None:
        rows.append(f"| CO | {v} µg/m³ | — "
                    f"| {air.get('co_emoji','')} {air.get('co_category','')} | 10 000 µg/m³ |")

    if not rows:
        return ""
    return (
        "\n\n| Pollutant | Concentration | AQI | Level | WHO Guideline |\n"
        "|-----------|--------------|-----|-------|---------------|\n"
        + "\n".join(rows)
    )


_DISCLAIMER = (
    "\n\n---\n"
    "> 📊 Data: Open-Meteo atmospheric model — not a physical monitor. "
    "AQI = US EPA method (not India's CPCB AQI). "
    "Official readings: **CPCB Sameer App** (India) | **AirNow.gov** (USA)."
)


def _fallback(
    message: str,
    air: Optional[dict],
    mentioned_place: Optional[str] = None,
    health_profile: Optional[list[str]] = None,
) -> str:
    """Smart rule-based fallback — always gives a useful, context-aware answer."""
    intent = _detect_intent(message)
    health = health_profile or []

    # ── No air data ───────────────────────────────────────────────────────
    if not air:
        if intent == "exercise":
            return (
                "🏃 To advise whether it's safe to exercise, I need your local air quality data.\n\n"
                "**Send a message** and I'll request your device location, or tap **Set location** "
                "to enter your city.\n\n"
                "**General thresholds:**\n"
                "- 🟢 AQI ≤ 50 → Excellent — go ahead\n"
                "- 🟡 AQI 51–100 → Fine for most; sensitive groups take care\n"
                "- 🟠 AQI 101–150 → Short sessions only; avoid rush hour\n"
                "- 🔴 AQI > 150 → Indoor exercise recommended today"
            )
        if intent == "location":
            return (
                "📍 I don't have your location yet.\n\n"
                "**Allow location access** when prompted on your first message, or click "
                "**Set location** to enter your city manually."
            )
        if intent in ("indoor", "sustainability", "general"):
            return (
                "🏠 **Top indoor air quality improvements:**\n\n"
                "1. **Ventilate smartly** — open windows during low-pollution hours (early morning), "
                "close them when outdoor AQI is high\n"
                "2. **Air purifier** — HEPA + activated carbon; size by CADR rating for your room\n"
                "3. **Houseplants** — spider plant, peace lily, pothos, snake plant help with VOCs\n"
                "4. **Reduce indoor sources** — avoid incense, candles, gas cooking without exhaust fan\n"
                "5. **Clean regularly** — HEPA vacuum, damp mopping, change AC filters every 3 months\n"
                "6. **Humidity control** — keep 40–60% RH to suppress mould and dust mites\n"
                "7. **No-shoes policy** — reduces dust and street pollutants tracked indoors\n\n"
                "Share your location to also see whether outdoor air is currently safe to let in."
            )
        return (
            "I'm **BreatheWise** — your air quality and sustainable living guide.\n\n"
            "Try asking:\n"
            "- 🏃 *Can I go jogging today?*\n"
            "- 📍 *What's my exact location?*\n"
            "- 🏠 *How can I improve indoor air quality?*\n"
            "- 🌿 *Best air-purifying plants for my home?*\n"
            "- 🌍 *Can I jog in New York today?*\n\n"
            "Send a message and I'll fetch real air data for your location."
        )

    # ── We have air data ──────────────────────────────────────────────────
    place   = air.get("place", {})
    loc     = place.get("readable_name") or place.get("city") or "your location"
    lat     = air.get("latitude", "?")
    lon     = air.get("longitude", "?")
    ts      = air.get("timestamp", "")
    pm25    = air.get("pm2_5")
    pm10    = air.get("pm10")
    no2     = air.get("nitrogen_dioxide")
    o3      = air.get("ozone")
    aqi     = air.get("overall_aqi_estimate") or air.get("pm25_us_aqi_estimate")
    cat     = air.get("overall_category") or air.get("pm25_category") or "Unknown"
    oe      = air.get("overall_emoji", "")
    window  = air.get("best_outdoor_window")

    # ── LOCATION INTENT ───────────────────────────────────────────────────
    if intent == "location":
        suburb   = place.get("suburb", "")
        city     = place.get("city", "")
        district = place.get("district", "")
        state    = place.get("state", "")
        country  = place.get("country", "")
        full_addr = place.get("display_name", loc)

        lines = ["**📍 Your location** (from device GPS):\n"]
        if suburb:   lines.append(f"- **Locality:** {suburb}")
        if city:     lines.append(f"- **City:** {city}")
        if district: lines.append(f"- **District:** {district}")
        if state:    lines.append(f"- **State:** {state}")
        if country:  lines.append(f"- **Country:** {country}")
        lines.append(f"- **Coordinates:** {lat}°N, {lon}°E")
        lines.append(f"\n*Full address: {full_addr}*")
        lines.append(
            f"\n**Current air quality:** {oe} AQI {aqi} — {cat}"
            + (f" (as of {ts})" if ts else "")
        )
        lines.append(_DISCLAIMER)
        return "\n".join(lines)

    # ── EXERCISE INTENT ───────────────────────────────────────────────────
    if intent in ("exercise", "forecast"):
        # Apply stricter thresholds for sensitive groups
        is_sensitive = bool(set(health) & {"asthma", "copd", "heart_disease", "children", "elderly", "pregnancy"})

        if aqi is None:
            verdict  = "⚠️ Couldn't determine — data incomplete"
            advice   = "Check official sources before heading out."
            best_t   = "Early morning is generally best."
            precaution = ""
        elif aqi <= 50:
            verdict    = "✅ **Excellent — perfect conditions for outdoor exercise!**"
            advice     = "Air quality is great. No restrictions — enjoy your run."
            best_t     = "Any time is fine. Early morning (5–7 AM) is freshest."
            precaution = "No special precautions needed. Stay hydrated."
        elif aqi <= 100:
            verdict    = "🟡 **Generally safe — go ahead with minor care**"
            advice     = ("Most healthy adults can exercise normally. "
                          + ("⚠️ Since you're in a sensitive group, keep sessions under 30 min. " if is_sensitive else "")
                          + "Avoid high-intensity effort if you feel any irritation.")
            best_t     = "Early morning (5–7 AM) before traffic. Avoid 11 AM–4 PM when ozone peaks."
            precaution = "Choose tree-lined routes away from main roads. Light mask if you have respiratory issues."
        elif aqi <= 150:
            verdict    = "🟠 **Caution — short sessions only**"
            advice     = ("Healthy adults: OK for a light jog under 30 min. "
                          + ("⚠️ Your health profile suggests staying indoors today. " if is_sensitive else "")
                          + "Children, elderly, and those with asthma/heart conditions should stay indoors.")
            best_t     = "Early morning only (before 7 AM). Avoid afternoons completely."
            precaution = "N95/KN95 mask recommended. Shower and change clothes after outdoor activity."
        elif aqi <= 200:
            verdict    = "🔴 **Not recommended — unhealthy for all**"
            advice     = "Avoid vigorous outdoor exercise. Even healthy adults may feel effects."
            best_t     = "If essential, 5–6 AM before traffic builds."
            precaution = "N95 mask essential. Indoor workouts strongly preferred."
        else:
            verdict    = "⚫ **Avoid — hazardous air quality**"
            advice     = "Do NOT exercise outdoors. Stay indoors with windows closed."
            best_t     = "Wait for air quality to improve significantly."
            precaution = "Air purifier on. Check official sources for alerts."

        result = (
            f"{verdict}\n\n"
            f"📍 **{loc}** — Overall AQI: **{aqi}** ({cat})\n\n"
            f"{advice}\n\n"
            f"⏰ **Best time:** {best_t}\n"
        )
        if precaution:
            result += f"🛡️ **Precaution:** {precaution}\n"

        # Forecast window
        if window:
            result += (
                f"\n📅 **Best window today (from forecast):** "
                f"**{window['display_time']}** — "
                f"AQI {window['pm25_aqi']} ({window.get('pm25_category', '')})"
            )
            if window.get("o3_level") and window.get("o3_emoji"):
                result += f", Ozone: {window['o3_emoji']} {window['o3_level']}"
            result += "\n"

        # Ozone warning
        if o3 and o3 > 120:
            result += f"\n⚠️ **Ozone is elevated ({o3} µg/m³)** — avoid outdoor exercise 10 AM–6 PM.\n"

        result += _build_pollutant_table(air) + _DISCLAIMER
        return result

    # ── AQI / POLLUTION INTENT ────────────────────────────────────────────
    if intent == "aqi":
        health_note = air.get("overall_health_note", "")
        result = (
            f"**📍 {loc}**" + (f" *(data as of {ts})*\n\n" if ts else "\n\n") +
            f"{oe} **Overall AQI: {aqi} — {cat}**\n"
            f"{health_note}\n"
        )
        if pm25 and pm25 > 15:
            result += f"\n⚠️ PM2.5 is **above WHO 24h guideline** ({pm25} µg/m³ vs 15 µg/m³).\n"
        if o3 and o3 > 100:
            result += f"⚠️ Ozone elevated ({o3} µg/m³) — typically peaks in the afternoon.\n"
        result += _build_pollutant_table(air) + _DISCLAIMER
        return result

    # ── INDOOR INTENT ─────────────────────────────────────────────────────
    if intent == "indoor":
        outdoor_note = ""
        if aqi is not None:
            if aqi > 100:
                outdoor_note = (
                    f"\n\n⚠️ **Outdoor air is currently {cat} (AQI {aqi}) at {loc}** — "
                    "keep windows closed and run an air purifier until AQI improves."
                )
            else:
                outdoor_note = (
                    f"\n\n✅ **Outdoor air is currently {cat} (AQI {aqi}) at {loc}** — "
                    "it's a good time to ventilate your home."
                )
        return (
            "🏠 **Indoor Air Quality Guide:**\n\n"
            "1. **Ventilate at the right time** — open windows when outdoor AQI < 50. "
            "Close them on high-pollution days.\n"
            "2. **Air purifier** — HEPA + activated carbon filter, sized for your room (CADR rating).\n"
            "3. **Reduce indoor sources** — avoid incense, candles, gas cooking without exhaust fan.\n"
            "4. **Houseplants** — spider plant, peace lily, pothos, snake plant help with VOCs.\n"
            "5. **Clean regularly** — HEPA vacuum, damp mop, change AC filters every 3 months.\n"
            "6. **Humidity** — maintain 40–60% RH to prevent mould and dust mites.\n"
            "7. **No-shoes policy** — stops dust and street pollutants at the door.\n"
            "8. **Cooking ventilation** — always use exhaust fan; gas stoves produce NO₂."
            + outdoor_note
        )

    # ── SUSTAINABILITY INTENT ─────────────────────────────────────────────
    if intent == "sustainability":
        return (
            "🌍 **Low-emission daily choices that reduce air pollution:**\n\n"
            "**🚶 Active transport**\n"
            "- Walking or cycling for trips under 5 km cuts your personal NO₂ and PM2.5 contribution to zero.\n"
            "- Use cycling lanes or quieter routes — pollution near main roads is 2–3× higher.\n\n"
            "**🚌 Public transport**\n"
            "- Bus and metro per-passenger emissions are 5–10× lower than a solo car trip.\n"
            "- Electric buses and metro are even cleaner.\n\n"
            "**🏠 At home**\n"
            "- Switch to induction cooking (gas produces indoor NO₂).\n"
            "- Dry clothes naturally; tumble dryers use significant energy.\n"
            "- Plant trees or support urban greening — trees filter PM2.5 and cool the microclimate.\n\n"
            "**🛒 Purchasing**\n"
            "- Buy local produce — lower transport emissions.\n"
            "- Reduce meat consumption; livestock is a major methane and NH₃ source.\n\n"
            f"📍 Current air at **{loc}**: {oe} AQI **{aqi}** — {cat}"
        )

    # ── GENERAL CATCH-ALL ─────────────────────────────────────────────────
    return (
        "I'm **BreatheWise** — specialising in air quality and sustainable living.\n\n"
        f"📍 Current air at **{loc}**: {oe} AQI **{aqi}** — {cat}" +
        (f" (as of {ts})" if ts else "") +
        "\n\nAsk me something like:\n"
        "- *Can I go jogging today?*\n"
        "- *What's my exact location?*\n"
        "- *How do I improve indoor air quality?*\n"
        "- *What does PM2.5 mean for my health?*\n"
        "- *Sustainable transport options near me?*"
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_prompt(
    message:         str,
    air:             Optional[dict],
    history:         list,
    language:        str,
    mentioned_place: Optional[str] = None,
    health_profile:  Optional[list[str]] = None,
    intent:          str = "general",
) -> str:
    """Build a rich, structured JSON prompt for the AI model."""
    context: dict = {
        "user_question":        message,
        "detected_intent":      intent,
        "language":             language,
        "conversation_history": history[-8:],  # last 8 messages for better memory
        "air_quality_data":     air or None,
    }

    if health_profile:
        context["user_health_profile"] = health_profile
        context["health_note"] = (
            f"User has mentioned: {', '.join(health_profile)}. "
            "Apply more conservative thresholds and more specific precautions."
        )

    if mentioned_place:
        context["user_asked_about_place"] = mentioned_place
        context["location_note"] = (
            f"The user asked about '{mentioned_place}'. "
            f"The air_quality_data IS for '{mentioned_place}', not their GPS. "
            f"Be explicit that you're showing data for {mentioned_place}."
        )

    if air and air.get("best_outdoor_window"):
        w = air["best_outdoor_window"]
        context["forecast_highlight"] = (
            f"Best outdoor window today: {w['display_time']} "
            f"(PM2.5 AQI {w['pm25_aqi']} — {w.get('pm25_category', '')}). "
            "Mention this if the user is asking about exercise timing."
        )

    instructions = (
        "Answer the user's question naturally, helpfully and concisely. "
        "Use air_quality_data only when it adds value to the answer. "
        "Do NOT robotically list all pollutants for every question. "
        "If the user has health conditions, adapt thresholds accordingly. "
        "If the user asked about a specific city, make clear the data is for that place. "
        "Include the forecast window in exercise recommendations when available."
    )
    return instructions + "\n\n" + json.dumps(context, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# AI provider calls
# ---------------------------------------------------------------------------

async def _call_gemini(prompt: str) -> str:
    """Call Google Gemini with system instruction and return the response text."""
    from google.genai import types
    response = await _gemini_client.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.25,         # slightly creative but grounded
            max_output_tokens=2048,
        ),
    )
    return (response.text or "").strip()


async def _call_openai_compat(prompt: str) -> str:
    """Call an OpenAI-compatible endpoint (OpenRouter or OpenAI directly)."""
    model = "google/gemini-flash-latest" if _PROVIDER == "openrouter" else "gpt-4o-mini"
    response = await _openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.25,
        max_tokens=2048,
    )
    return (response.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def generate_answer(
    message:         str,
    air:             Optional[dict],
    history:         list,
    language:        str,
    mentioned_place: Optional[str] = None,
) -> tuple[str, str]:
    """Generate a contextual, expert-level answer.

    Parameters
    ----------
    message:         User's latest message.
    air:             Rich air quality dict (or None if unavailable).
    history:         Previous conversation turns.
    language:        Target language (e.g. "en").
    mentioned_place: City extracted from message (overrides GPS location).

    Returns
    -------
    (answer_text, provider_name)
    """
    intent         = _detect_intent(message)
    health_profile = _extract_health_profile(history)

    # ── Try AI provider ───────────────────────────────────────────────────
    if _PROVIDER != "fallback":
        prompt = _build_prompt(
            message, air, history, language, mentioned_place, health_profile, intent
        )
        try:
            if _PROVIDER == "gemini":
                answer = await _call_gemini(prompt)
            else:
                answer = await _call_openai_compat(prompt)

            if answer:
                return answer, _PROVIDER

        except Exception as exc:
            logger.error("AI provider error (%s): %s", _PROVIDER, exc, exc_info=True)
            # Fall through to smart fallback

    # ── Smart rule-based fallback ─────────────────────────────────────────
    return _fallback(message, air, mentioned_place, health_profile), "fallback"
