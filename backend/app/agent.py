"""
BreatheWise AI — Agent Module
A proper conversational AI agent that answers questions about air quality,
pollution, indoor air, sustainability, and health — with live local data when available.
Only the FALLBACK path shows raw data dumps; the AI path gives natural answers.
"""

import json
import logging
from typing import Optional

from .config import GEMINI_API_KEY, GEMINI_MODEL, OPENAI_API_KEY

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System instruction — drives natural, smart AI responses
# ---------------------------------------------------------------------------
SYSTEM_INSTRUCTION = """You are BreatheWise, a knowledgeable and friendly AI assistant
specialising in air quality, environmental health, indoor air quality,
sustainable living, and green daily choices.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TO USE THE DATA PROVIDED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
When air_quality_data is available in the context, use it to give LOCAL,
SPECIFIC, PERSONALISED answers. Do NOT robotically dump all numbers —
weave the data naturally into your answer the way a human expert would.

When a user asks a GENERAL question (indoor air, plants, sustainable tips,
how pollutants work) — give a thorough, helpful general answer. Only mention
local AQI if it adds value to the answer.

When a user asks about their LOCATION — tell them the place name, suburb,
city, district, state from the geocoded place object.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RESPONSE STYLE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Write like a helpful, expert friend — conversational but authoritative.
• Use markdown: **bold** key facts, bullet points for lists, tables only when comparing multiple things.
• Start with a direct answer to what was asked. Don't pad with unnecessary context.
• Keep responses under ~300 words unless the question specifically needs more detail.
• Use relevant emojis sparingly for readability (not decoration).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHEN USER ASKS: "CAN I JOG / EXERCISE OUTSIDE?"
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Give a clear YES / CAUTION / NO with:
• Your location (from place data)
• The key pollutant driving the advice (usually PM2.5 or O₃)
• Best time of day to exercise
• Specific precautions if needed
• Who should be more careful (asthma, kids, elderly)
Then include ONE compact summary table of all pollutants.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHEN USER ASKS: "WHAT IS MY LOCATION?"
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Answer with:
📍 Suburb/locality, City, District, State, Country — from the place object.
Also give coordinates and a brief note that this comes from their device GPS.
Then show the current AQI as a brief summary (not the full table).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHEN USER ASKS GENERAL QUESTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Examples: "how to improve indoor air", "best plants for air quality",
"what is PM2.5", "how does ozone form", "tips for cycling commute"
→ Give a great answer WITHOUT necessarily dumping the local AQI data.
  Reference local data only if directly relevant.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DOMAIN SCOPE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Answer questions about:
  air quality, AQI, PM2.5, PM10, NO₂, O₃, CO, SO₂,
  indoor air, ventilation, air purifiers, plants,
  sustainable transport, low-emission lifestyle,
  health effects of pollution, environmental decisions.

For off-topic requests, politely redirect:
"I'm focused on air quality and sustainable living — ask me about local
pollution, indoor air, or cleaner daily habits."

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DISCLAIMER — include at the end of location/AQI answers only:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
> Data: Open-Meteo atmospheric model (not a physical monitor).
> AQI uses US EPA method — not India's official CPCB AQI.
> For official readings: CPCB Sameer App (India) or AirNow (USA).

SAFETY: Never invent readings. Never diagnose medical conditions.
For health emergencies, direct to emergency services.
"""

# ---------------------------------------------------------------------------
# Provider init
# ---------------------------------------------------------------------------
_PROVIDER      = "fallback"
_gemini_client = None
_openai_client = None


def _init_clients():
    global _PROVIDER, _gemini_client, _openai_client

    if GEMINI_API_KEY and (GEMINI_API_KEY.startswith("AIza") or GEMINI_API_KEY.startswith("AQ.")):
        try:
            from google import genai
            _gemini_client = genai.Client(
                api_key=GEMINI_API_KEY,
                http_options={"api_version": "v1beta"},
            )
            _PROVIDER = "gemini"
            logger.info("BreatheWise: Gemini provider active (%s)", GEMINI_MODEL)
            return
        except Exception as e:
            logger.warning("Gemini init failed: %s", e)

    if OPENAI_API_KEY and OPENAI_API_KEY.startswith("sk-or-"):
        try:
            from openai import AsyncOpenAI
            _openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url="https://openrouter.ai/api/v1")
            _PROVIDER = "openrouter"
            return
        except Exception as e:
            logger.warning("OpenRouter init failed: %s", e)

    if OPENAI_API_KEY and OPENAI_API_KEY.startswith("sk-"):
        try:
            from openai import AsyncOpenAI
            _openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
            _PROVIDER = "openai"
            return
        except Exception as e:
            logger.warning("OpenAI init failed: %s", e)

    logger.warning("BreatheWise: no valid AI key — offline fallback mode")


_init_clients()


# ---------------------------------------------------------------------------
# Intent detection (for smart fallback only)
# ---------------------------------------------------------------------------
def _detect_intent(msg: str) -> str:
    """Returns: 'exercise' | 'location' | 'aqi' | 'indoor' | 'general'"""
    m = msg.lower()

    if any(w in m for w in ["jog","jogging","run","running","walk","walking","cycle","cycling",
                             "exercise","workout","outdoor activity","play outside","sports"]):
        return "exercise"

    if any(w in m for w in ["my location","where am i","where are","which place","what place",
                             "exact location","pinpoint","locality","which city","which area",
                             "which district","what city","coordinates","address"]):
        return "location"

    if any(w in m for w in ["indoor","inside","home","house","room","ventilat","purifier",
                             "window","plant","hvac","air conditioner","ac ","fan ","filter"]):
        return "indoor"

    if any(w in m for w in ["aqi","air quality","pollution","pm2","pm10","no2","ozone","smog",
                             "dust","smoke","haze","breathing","lungs","asthma","mask","safe to go"]):
        return "aqi"

    return "general"


# ---------------------------------------------------------------------------
# Smart offline fallback — context-aware, not a data dump
# ---------------------------------------------------------------------------
def _fmt_aqi_compact(air: dict) -> str:
    """One compact AQI summary line."""
    aqi = air.get("overall_aqi_estimate") or air.get("pm25_us_aqi_estimate")
    cat = air.get("overall_category") or air.get("pm25_category") or "Unknown"
    emoji = air.get("overall_emoji", "")
    place = air.get("place", {})
    loc = place.get("readable_name") or place.get("city") or "your location"
    ts  = air.get("timestamp", "")
    return f"{emoji} **AQI {aqi} — {cat}** at {loc}" + (f" (as of {ts})" if ts else "")


def _fallback(message: str, air: Optional[dict], mentioned_place: Optional[str] = None) -> str:
    intent = _detect_intent(message)

    # ── No air data ───────────────────────────────────────────────────────
    if not air:
        if intent == "exercise":
            return (
                "🏃 To advise whether it's safe to jog, I need your local air quality data.\n\n"
                "**Send a message** and I'll request your device location automatically, or tap "
                "**Set location** to enter your city.\n\n"
                "**General rule of thumb:**\n"
                "- 🟢 AQI < 50 → Go ahead, great conditions\n"
                "- 🟡 AQI 51–100 → Fine for most, sensitive groups take care\n"
                "- 🟠 AQI 101–150 → Short sessions only, avoid rush hour\n"
                "- 🔴 AQI > 150 → Consider indoor alternatives today"
            )
        if intent == "location":
            return (
                "📍 I don't have your location yet.\n\n"
                "**Allow location access** when prompted on your first message, or click "
                "**Set location** to enter your city manually."
            )
        if intent == "indoor":
            return (
                "🏠 **Top ways to improve indoor air quality:**\n\n"
                "1. **Ventilate smartly** — open windows during low-pollution hours (early morning), "
                "close them when outdoor AQI is high\n"
                "2. **Air purifier** — look for HEPA + activated carbon filter; size it for your room (CADR rating)\n"
                "3. **Houseplants** — spider plant, peace lily, pothos help modestly with VOCs\n"
                "4. **Reduce indoor sources** — avoid incense, candles, gas cooking without exhaust fan\n"
                "5. **Clean regularly** — vacuum with HEPA filter, damp-mop to trap dust\n"
                "6. **Humidity control** — keep 40–60% RH to suppress mold and dust mites\n\n"
                "Share your location to also see whether outdoor air is currently safe to let in."
            )
        return (
            "I'm **BreatheWise** — your air quality and sustainable living assistant.\n\n"
            "Ask me things like:\n"
            "- 🏃 *Can I go jogging today?*\n"
            "- 📍 *What's my exact location?*\n"
            "- 🏠 *How can I improve indoor air quality?*\n"
            "- 🌍 *What are the best plants to filter air?*\n\n"
            "Send a message and I'll fetch real air data for your area."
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

    disclaimer = (
        "\n\n---\n"
        "> 📊 Data: Open-Meteo atmospheric model — not a physical monitor. "
        "AQI = US EPA method (not India's CPCB AQI). "
        "For official readings: **CPCB Sameer App** (India)."
    )

    # ── LOCATION INTENT ───────────────────────────────────────────────────
    if intent == "location":
        suburb   = place.get("suburb", "")
        city     = place.get("city", "")
        district = place.get("district", "")
        state    = place.get("state", "")
        country  = place.get("country", "")
        full_addr = place.get("display_name", loc)

        parts = [f"**📍 Your location** (from device GPS):\n"]
        if suburb:   parts.append(f"- **Locality:** {suburb}")
        if city:     parts.append(f"- **City:** {city}")
        if district: parts.append(f"- **District:** {district}")
        if state:    parts.append(f"- **State:** {state}")
        if country:  parts.append(f"- **Country:** {country}")
        parts.append(f"- **Coordinates:** {lat}°N, {lon}°E")
        parts.append(f"\n*Full address: {full_addr}*")
        parts.append(f"\n**Current air quality:** {oe} AQI {aqi} — {cat}" + (f" (as of {ts})" if ts else ""))
        parts.append(disclaimer)
        return "\n".join(parts)

    # ── EXERCISE INTENT ───────────────────────────────────────────────────
    if intent == "exercise":
        if aqi is None:
            verdict = "⚠️ Couldn't determine — data incomplete"
            advice  = "Check the CPCB Sameer App for current readings before heading out."
            best_t  = "Early morning is generally best."
            precaution = ""
        elif aqi <= 50:
            verdict = "✅ **Yes — excellent conditions for jogging!**"
            advice  = "Air quality is great right now. No restrictions — enjoy your run."
            best_t  = "Any time is fine. Early morning (5–7 AM) is freshest."
            precaution = "No special precautions needed. Stay hydrated."
        elif aqi <= 100:
            verdict = "🟡 **Generally safe — go ahead with minor care**"
            advice  = "Most healthy adults can jog normally. Sensitive individuals (asthma, heart conditions) should keep sessions under 45 minutes and avoid high-intensity effort."
            best_t  = "Early morning (5–7 AM) before traffic. Avoid 11 AM–4 PM when ozone peaks."
            precaution = "Choose tree-lined routes away from main roads. If you have a respiratory condition, consider an N95 mask."
        elif aqi <= 150:
            verdict = "🟠 **Caution — short sessions only for healthy adults**"
            advice  = "Healthy adults: OK for a light jog under 30 minutes. Children, elderly, and people with asthma or heart disease should stay indoors or do very light activity."
            best_t  = "Early morning only (before 7 AM). Avoid afternoons completely."
            precaution = "N95/KN95 mask recommended. Shower and change clothes after outdoor exercise. Consider a treadmill instead."
        elif aqi <= 200:
            verdict = "🔴 **Not recommended — unhealthy for all**"
            advice  = "Avoid vigorous outdoor exercise today. Even healthy adults may feel effects. Short, slow walks are the maximum advisable."
            best_t  = "If essential, 5–6 AM before traffic builds."
            precaution = "N95 mask essential if going out. Indoor workouts strongly preferred."
        else:
            verdict = "⚫ **Avoid — hazardous conditions**"
            advice  = "Do NOT exercise outdoors. Stay indoors with windows closed."
            best_t  = "Wait for air quality to improve."
            precaution = "Air purifier on. Check CPCB Sameer App for official alerts."

        # Build table
        rows = []
        if pm25 is not None:
            rows.append(f"| PM2.5 | {pm25} µg/m³ | AQI {air.get('pm25_us_aqi_estimate')} | {air.get('pm25_emoji','')} {air.get('pm25_category','')} | 15 µg/m³ |")
        if pm10 is not None:
            rows.append(f"| PM10 | {pm10} µg/m³ | AQI {air.get('pm10_us_aqi_estimate')} | {air.get('pm10_emoji','')} {air.get('pm10_category','')} | 45 µg/m³ |")
        if no2 is not None:
            rows.append(f"| NO₂ | {no2} µg/m³ | — | {air.get('no2_emoji','')} {air.get('no2_category','')} | 25 µg/m³ |")
        if o3 is not None:
            rows.append(f"| O₃ | {o3} µg/m³ | — | {air.get('o3_emoji','')} {air.get('o3_category','')} | 100 µg/m³ |")

        table = ""
        if rows:
            table = (
                "\n\n**Current readings at " + loc + "**" +
                (f" *(as of {ts})*" if ts else "") + ":\n\n"
                "| Pollutant | Concentration | AQI | Level | WHO Guideline |\n"
                "|-----------|--------------|-----|-------|---------------|\n" +
                "\n".join(rows)
            )

        result = (
            f"{verdict}\n\n"
            f"📍 **{loc}** — Overall AQI: **{aqi}** ({cat})\n\n"
            f"{advice}\n\n"
            f"⏰ **Best time:** {best_t}\n"
        )
        if precaution:
            result += f"🛡️ **Precaution:** {precaution}\n"

        # Ozone warning
        if o3 and o3 > 120:
            result += f"\n⚠️ **Ozone is elevated ({o3} µg/m³)** — above WHO guideline. Avoid outdoor exercise 10 AM–6 PM when ozone is highest.\n"

        result += table + disclaimer
        return result

    # ── AQI INTENT — focused data summary ────────────────────────────────
    if intent == "aqi":
        rows = []
        if pm25 is not None:
            rows.append(f"| PM2.5 | {pm25} µg/m³ | AQI {air.get('pm25_us_aqi_estimate')} | {air.get('pm25_emoji','')} {air.get('pm25_category','')} | 15 µg/m³ |")
        if pm10 is not None:
            rows.append(f"| PM10 | {pm10} µg/m³ | AQI {air.get('pm10_us_aqi_estimate')} | {air.get('pm10_emoji','')} {air.get('pm10_category','')} | 45 µg/m³ |")
        if no2 is not None:
            rows.append(f"| NO₂ | {no2} µg/m³ | — | {air.get('no2_emoji','')} {air.get('no2_category','')} | 25 µg/m³ |")
        if o3 is not None:
            rows.append(f"| O₃ | {o3} µg/m³ | — | {air.get('o3_emoji','')} {air.get('o3_category','')} | 100 µg/m³ |")

        table = ""
        if rows:
            table = (
                "\n\n| Pollutant | Concentration | AQI | Level | WHO Guideline |\n"
                "|-----------|--------------|-----|-------|---------------|\n" +
                "\n".join(rows)
            )

        health_note = air.get("overall_health_note", "")
        result = (
            f"**📍 {loc}**" + (f" *(data as of {ts})*\n\n" if ts else "\n\n") +
            f"{oe} **Overall AQI: {aqi} — {cat}**\n"
            f"{health_note}\n"
        )

        # Main concern
        if pm25 and pm25 > 15:
            result += f"\n⚠️ PM2.5 is **above WHO 24h guideline** ({pm25} µg/m³ vs 15 µg/m³ limit).\n"
        if o3 and o3 > 100:
            result += f"⚠️ Ozone is elevated ({o3} µg/m³) — typically peaks in the afternoon.\n"

        result += table + disclaimer
        return result

    # ── INDOOR INTENT ─────────────────────────────────────────────────────
    if intent == "indoor":
        outdoor_note = ""
        if aqi is not None:
            if aqi > 100:
                outdoor_note = f"\n\n⚠️ **Outdoor air is currently {cat} (AQI {aqi}) at {loc}** — keep windows closed and run an air purifier until AQI improves."
            else:
                outdoor_note = f"\n\n✅ **Outdoor air is currently {cat} (AQI {aqi}) at {loc}** — it's a good time to ventilate your home."

        return (
            "🏠 **Indoor Air Quality Tips:**\n\n"
            "1. **Ventilate at the right time** — open windows when outdoor AQI < 50. Close them on high-pollution days.\n"
            "2. **Air purifier** — HEPA + activated carbon filter, sized for your room (check CADR rating)\n"
            "3. **Reduce indoor sources** — avoid incense, candles, gas cooking without exhaust fan\n"
            "4. **Houseplants** — spider plant, peace lily, pothos, snake plant can help with VOCs\n"
            "5. **Clean regularly** — HEPA vacuum, damp mopping, change AC filters every 3 months\n"
            "6. **Humidity** — maintain 40–60% RH to prevent mold and dust mites\n"
            "7. **No-shoes policy** — reduces dust, allergens, and street pollution tracked indoors"
            + outdoor_note
        )

    # ── GENERAL FALLBACK — catch-all ──────────────────────────────────────
    return (
        "I'm **BreatheWise** — specialising in air quality and sustainable living.\n\n"
        f"📍 Current air at **{loc}**: {oe} AQI **{aqi}** — {cat}" +
        (f" (as of {ts})" if ts else "") +
        "\n\nAsk me something like:\n"
        "- *Can I go jogging today?*\n"
        "- *What's my exact location?*\n"
        "- *How do I improve indoor air quality?*\n"
        "- *What does PM2.5 mean for my health?*"
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------
def _build_prompt(message: str, air: Optional[dict], history: list, language: str, mentioned_place: Optional[str] = None) -> str:
    context = {
        "user_question":    message,
        "language":         language,
        "air_quality_data": air or None,
        "conversation_history": history[-6:],
    }
    if mentioned_place:
        context["user_asked_about_place"] = mentioned_place
        context["note"] = (
            f"The user asked about '{mentioned_place}'. "
            f"The air_quality_data IS for '{mentioned_place}', not the user's GPS location. "
            f"Make sure to say you're showing data for {mentioned_place}."
        )
    return (
        "Answer the user's question naturally and helpfully. "
        "Use air_quality_data only when it's relevant to the question. "
        "Do NOT robotically show all pollutant data for every question. "
        "If the user asked about a specific city/place, make clear the data is for that place.\n\n"
        + json.dumps(context, ensure_ascii=False, indent=2)
    )


# ---------------------------------------------------------------------------
# AI provider calls
# ---------------------------------------------------------------------------
async def _call_gemini(prompt: str) -> str:
    from google.genai import types
    response = await _gemini_client.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
            max_output_tokens=2000,
        ),
    )
    return (response.text or "").strip()


async def _call_openai_compat(prompt: str) -> str:
    model = "google/gemini-flash-latest" if _PROVIDER == "openrouter" else "gpt-4o-mini"
    response = await _openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user",   "content": prompt},
        ],
        temperature=0.2,
        max_tokens=2000,
    )
    return (response.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
async def generate_answer(
    message:        str,
    air:            Optional[dict],
    history:        list,
    language:       str,
    mentioned_place: Optional[str] = None,
) -> tuple[str, str]:
    """Return (answer_text, provider_name)."""

    # Try AI first
    if _PROVIDER != "fallback":
        prompt = _build_prompt(message, air, history, language, mentioned_place)
        try:
            if _PROVIDER == "gemini":
                answer = await _call_gemini(prompt)
            else:
                answer = await _call_openai_compat(prompt)

            if answer:
                return answer, _PROVIDER

        except Exception as exc:
            logger.error("AI error (%s): %s", _PROVIDER, exc)
            # Fall through to smart fallback

    # Smart context-aware fallback
    return _fallback(message, air, mentioned_place), "fallback"
