"""
BreatheWise AI — FastAPI backend
Handles location extraction from messages so users can ask about any city.
"""
import re
import logging
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from .schemas import ChatRequest, Location
from .air_quality import fetch_air_quality
from .agent import generate_answer
from .config import FRONTEND_ORIGIN

logger = logging.getLogger(__name__)

app = FastAPI(title="BreatheWise AI API", version="0.2.0")
def _cors_origins() -> list[str]:
    """Build CORS allow-list: explicit origin + localhost + *.vercel.app wildcard."""
    origins = ["http://localhost:5173", "http://localhost:3000"]
    if FRONTEND_ORIGIN:
        origins.append(FRONTEND_ORIGIN)
    return origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

conversations: dict = {}

# ---------------------------------------------------------------------------
# Location extraction helpers
# ---------------------------------------------------------------------------

# Common words to skip so we don't geocode "New", "Best", "Good" etc.
_SKIP_WORDS = {
    "new", "best", "good", "bad", "safe", "unsafe", "healthy", "unhealthy",
    "today", "tomorrow", "morning", "evening", "night", "day", "week",
    "outdoor", "indoor", "inside", "outside", "home", "house", "here",
    "my", "the", "a", "an", "this", "that", "which", "what", "where",
    "how", "can", "should", "will", "would", "could", "is", "are", "am",
    "i", "me", "we", "you", "it", "air", "quality", "aqi", "pollution",
    "usa", "us", "uk", "india", "uae", "eu",          # keep country names as qualifiers
}

# Explicit location trigger phrases
_LOC_PATTERNS = [
    # "in New Jersey", "in New York City", "in Mumbai, India"
    r'\bin\s+((?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)*(?:,\s*(?:[A-Z][a-z]+|[A-Z]{2,3}))?)',
    # "at Chicago", "at Los Angeles"
    r'\bat\s+((?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)*)',
    # "for London", "for Delhi air quality"
    r'\bfor\s+((?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)*)(?:\s+air|\s+pollution|\s+aqi)?',
    # "New York, USA" / "Mumbai, India" / "Paris, France"
    r'\b((?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)*),\s*(?:USA|US|India|UK|UAE|Canada|Australia|France|Germany|Japan|China|Brazil)',
    # "New Jersey USA", "San Francisco California"
    r'\b((?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)*)\s+(?:USA|US|India|UK|UAE|Canada|Australia)',
]

def extract_location_from_message(message: str) -> str | None:
    """
    Try to extract an explicitly named city/region from the user's message.
    Returns a geocodable location string, or None if the user is asking about
    their current GPS location.
    """
    # First check if message is about "my location" / "here" — no extraction needed
    my_loc_terms = ["my location", "where i am", "where am i", "my area", "my city",
                    "here", "current location", "near me", "around me"]
    ml = message.lower()
    if any(t in ml for t in my_loc_terms):
        return None

    for pattern in _LOC_PATTERNS:
        m = re.search(pattern, message)
        if m:
            candidate = m.group(1).strip().rstrip(",")
            # Filter out single noise words
            words = candidate.lower().split()
            if len(words) == 1 and words[0] in _SKIP_WORDS:
                continue
            if len(candidate) >= 3:
                return candidate

    return None


async def geocode_place(place_name: str) -> Location | None:
    """
    Geocode a place name using Open-Meteo's free geocoding API.
    Returns a Location object or None if not found.
    """
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            r = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={
                    "name":     place_name,
                    "count":    1,
                    "language": "en",
                    "format":   "json",
                }
            )
            data = r.json()
            if data.get("results"):
                p = data["results"][0]
                return Location(
                    latitude=p["latitude"],
                    longitude=p["longitude"],
                    city=p.get("name", place_name),
                )
    except Exception as e:
        logger.warning("Geocoding '%s' failed: %s", place_name, e)
    return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "BreatheWise AI"}


@app.post("/api/location/air-quality")
async def air_quality_endpoint(location: Location):
    try:
        return await fetch_air_quality(location.latitude, location.longitude)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Air-quality provider unavailable: {exc}")


@app.post("/api/agent/chat")
async def chat(req: ChatRequest):
    # ── Determine which location to use for air quality ───────────────────
    location_to_use = req.location          # default: user's GPS
    mentioned_place = None                   # city name extracted from message
    location_note   = None                   # context note for the agent

    # Check if the user mentioned a specific city in their message
    extracted = extract_location_from_message(req.message)
    if extracted:
        geocoded = await geocode_place(extracted)
        if geocoded:
            location_to_use = geocoded
            mentioned_place = extracted
            if req.location:
                location_note = (
                    f"User asked about '{extracted}' (geocoded to "
                    f"{geocoded.latitude:.2f}°N, {geocoded.longitude:.2f}°E). "
                    f"Their GPS is at {req.location.latitude:.2f}°N, "
                    f"{req.location.longitude:.2f}°E — a different location."
                )
            else:
                location_note = f"User asked about '{extracted}' — no GPS location provided."

    # ── Fetch air quality data ────────────────────────────────────────────
    air = None
    if location_to_use:
        try:
            air = await fetch_air_quality(location_to_use.latitude, location_to_use.longitude)
            # Tag the air data with which location was asked about
            if mentioned_place:
                air["asked_about"] = mentioned_place
                air["location_note"] = location_note
        except Exception as e:
            logger.warning("Air quality fetch failed: %s", e)
            air = None

    # ── Generate answer ───────────────────────────────────────────────────
    cid     = req.conversation_id or "default"
    history = conversations.get(cid, [])

    try:
        answer, provider = await generate_answer(
            message=req.message,
            air=air,
            history=history,
            language=req.language,
            mentioned_place=mentioned_place,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI provider error: {exc}")

    history.extend([
        {"role": "user",      "content": req.message},
        {"role": "assistant", "content": answer},
    ])
    conversations[cid] = history[-16:]

    return {
        "conversation_id": cid,
        "answer":          answer,
        "provider":        provider,
        "air_quality":     air,
        "location_used":   bool(location_to_use),
        "asked_about":     mentioned_place,
    }
