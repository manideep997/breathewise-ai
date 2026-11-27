"""
BreatheWise AI — FastAPI Backend
=================================
Main application module.  Provides three REST endpoints:

  GET  /api/health                → service health check
  POST /api/location/air-quality  → fetch air quality for given coordinates
  POST /api/agent/chat            → conversational AI endpoint

Incoming messages are scanned for explicit city/place mentions; if one is
found it is geocoded and air quality is fetched for THAT city instead of the
user's GPS coordinates.  This lets users ask things like "can I jog in New
York?" and get the right data.

Conversation history is kept in a process-level dict (conversations).
On Vercel serverless this dict resets per cold start, which is acceptable for
an MVP.  For production persistence use Redis or a database.
"""
from __future__ import annotations

import logging
import re
import uuid
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .agent import generate_answer
from .air_quality import fetch_air_quality
from .config import FRONTEND_ORIGIN
from .schemas import ChatRequest, Location

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="BreatheWise AI API",
    version="2.0.0",
    description="Air quality conversational AI — powered by Open-Meteo + Google Gemini.",
)


def _cors_origins() -> list[str]:
    """Build CORS allow-list: dev localhost + any explicit production origin."""
    origins = ["http://localhost:5173", "http://localhost:3000"]
    if FRONTEND_ORIGIN:
        origins.append(FRONTEND_ORIGIN)
    return origins


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_origin_regex=r"https://.*\.vercel\.app",   # all Vercel preview URLs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-process conversation store: conversation_id → list of message dicts
conversations: dict[str, list[dict]] = {}

# ---------------------------------------------------------------------------
# Location extraction helpers
# ---------------------------------------------------------------------------

# Common noise words to skip so we don't geocode "New", "Best", etc.
_SKIP_WORDS: frozenset[str] = frozenset({
    "new", "best", "good", "bad", "safe", "unsafe", "healthy", "unhealthy",
    "today", "tomorrow", "morning", "evening", "night", "day", "week",
    "outdoor", "indoor", "inside", "outside", "home", "house", "here",
    "my", "the", "a", "an", "this", "that", "which", "what", "where",
    "how", "can", "should", "will", "would", "could", "is", "are", "am",
    "i", "me", "we", "you", "it", "air", "quality", "aqi", "pollution",
    "usa", "us", "uk", "india", "uae", "eu",
})

# Phrases that mean "my current GPS location" — do not geocode these
_MY_LOCATION_TERMS: tuple[str, ...] = (
    "my location", "where i am", "where am i", "my area", "my city",
    "here", "current location", "near me", "around me", "my place",
)

# Named-entity patterns that capture a city/region string from a sentence.
# Using IGNORECASE so "in new jersey" and "in New Jersey" both match.
_LOC_PATTERNS: list[re.Pattern] = [
    # "in New Jersey", "in new york city", "in Mumbai, India"
    re.compile(
        r'\bin\s+((?:[A-Z][a-zA-Z]+)(?:\s+[A-Z][a-zA-Z]+)*'
        r'(?:,\s*(?:[A-Z][a-zA-Z]+|[A-Z]{2,3}))?)',
        re.IGNORECASE,
    ),
    # "at Chicago", "at los angeles"
    re.compile(
        r'\bat\s+((?:[A-Z][a-zA-Z]+)(?:\s+[A-Z][a-zA-Z]+)*)',
        re.IGNORECASE,
    ),
    # "for London", "for delhi air quality"
    re.compile(
        r'\bfor\s+((?:[A-Z][a-zA-Z]+)(?:\s+[A-Z][a-zA-Z]+)*)(?:\s+air|\s+pollution|\s+aqi)?',
        re.IGNORECASE,
    ),
    # "New York, USA" / "Mumbai, India"
    re.compile(
        r'\b((?:[A-Z][a-zA-Z]+)(?:\s+[A-Z][a-zA-Z]+)*)'
        r',\s*(?:USA|US|India|UK|UAE|Canada|Australia|France|Germany|Japan|China|Brazil)',
        re.IGNORECASE,
    ),
    # "New Jersey USA", "San Francisco California"
    re.compile(
        r'\b((?:[A-Z][a-zA-Z]+)(?:\s+[A-Z][a-zA-Z]+)*)'
        r'\s+(?:USA|US|India|UK|UAE|Canada|Australia)',
        re.IGNORECASE,
    ),
]


def extract_location_from_message(message: str) -> Optional[str]:
    """Scan a user message for an explicitly named city or region.

    Returns a geocodable location string, or ``None`` when the user is
    asking about their current GPS location (e.g. "where am I?").
    """
    ml = message.lower()

    # Short-circuit: user is asking about their own current location
    if any(term in ml for term in _MY_LOCATION_TERMS):
        return None

    for pattern in _LOC_PATTERNS:
        m = pattern.search(message)
        if m:
            candidate = m.group(1).strip().rstrip(",")
            words = candidate.lower().split()
            # Skip single noise words
            if len(words) == 1 and words[0] in _SKIP_WORDS:
                continue
            # Must be at least 3 chars to be a real place name
            if len(candidate) >= 3:
                return candidate

    return None


async def geocode_place(place_name: str) -> Optional[Location]:
    """Forward-geocode a place name using Open-Meteo's free geocoding API.

    Returns a :class:`Location` object or ``None`` if the place was not found.
    """
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            resp = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": place_name, "count": 1, "language": "en", "format": "json"},
            )
            data = resp.json()
            if data.get("results"):
                p = data["results"][0]
                return Location(
                    latitude=p["latitude"],
                    longitude=p["longitude"],
                    city=p.get("name", place_name),
                )
    except Exception as exc:
        logger.warning("Geocoding '%s' failed: %s", place_name, exc)
    return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health() -> dict:
    """Service liveness probe."""
    return {"status": "ok", "service": "BreatheWise AI", "version": "2.0.0"}


@app.post("/api/location/air-quality")
async def air_quality_endpoint(location: Location) -> dict:
    """Fetch current air quality for explicit coordinates."""
    try:
        return await fetch_air_quality(location.latitude, location.longitude)
    except Exception as exc:
        logger.error("Air quality fetch failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"Air-quality provider unavailable: {exc}")


@app.post("/api/agent/chat")
async def chat(req: ChatRequest, request: Request) -> dict:
    """Main conversational AI endpoint.

    Workflow:
    1. Scan message for a named place → geocode → fetch air quality for that place.
    2. Fall back to user's GPS coordinates if no place was mentioned.
    3. Call the AI agent with message + air quality context + conversation history.
    4. Return structured JSON with the answer, provider, and air quality snapshot.
    """
    request_id = str(uuid.uuid4())[:8]
    logger.info("[%s] Chat request: %.80s", request_id, req.message)

    # ── 1. Determine which location to fetch air quality for ──────────────
    location_to_use: Optional[Location] = req.location
    mentioned_place: Optional[str]       = None
    location_note:   Optional[str]       = None

    extracted = extract_location_from_message(req.message)
    if extracted:
        geocoded = await geocode_place(extracted)
        if geocoded:
            location_to_use = geocoded
            mentioned_place = extracted
            location_note = (
                f"User asked about '{extracted}' "
                f"(geocoded to {geocoded.latitude:.2f}°N, {geocoded.longitude:.2f}°E)."
            )
            if req.location:
                location_note += (
                    f" Their GPS is at {req.location.latitude:.2f}°N, "
                    f"{req.location.longitude:.2f}°E — a different location."
                )
        else:
            logger.warning("[%s] Could not geocode '%s'", request_id, extracted)

    # ── 2. Fetch air quality data ─────────────────────────────────────────
    air: Optional[dict] = None
    if location_to_use:
        try:
            air = await fetch_air_quality(location_to_use.latitude, location_to_use.longitude)
            if mentioned_place:
                air["asked_about"]   = mentioned_place
                air["location_note"] = location_note
        except Exception as exc:
            logger.warning("[%s] Air quality fetch failed: %s", request_id, exc)

    # ── 3. Generate AI answer ─────────────────────────────────────────────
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
        logger.error("[%s] Agent error: %s", request_id, exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"AI provider error: {exc}")

    # ── 4. Update conversation history (keep last 20 turns) ───────────────
    history.extend([
        {"role": "user",      "content": req.message},
        {"role": "assistant", "content": answer},
    ])
    conversations[cid] = history[-20:]

    logger.info("[%s] Response via %s (%.60s…)", request_id, provider, answer[:60])

    return {
        "conversation_id": cid,
        "request_id":      request_id,
        "answer":          answer,
        "provider":        provider,
        "air_quality":     air,
        "location_used":   bool(location_to_use),
        "asked_about":     mentioned_place,
    }
