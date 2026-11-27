"""
BreatheWise AI — Full system test
Run: .venv\Scripts\python.exe test_all.py
"""
import asyncio, os, sys

# ── Load .env ──────────────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv(dotenv_path=".env")
API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL   = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

print("=" * 60)
print("BreatheWise AI — System Test")
print("=" * 60)
print(f"API Key  : {API_KEY[:10]}… (len={len(API_KEY)})")
print(f"Model    : {MODEL}")
print()

TESTS_PASSED = 0
TESTS_FAILED = 0

def ok(label):
    global TESTS_PASSED
    TESTS_PASSED += 1
    print(f"  ✅ {label}")

def fail(label, e=""):
    global TESTS_FAILED
    TESTS_FAILED += 1
    print(f"  ❌ {label}: {e}")

# ── Test 1: google-genai import ────────────────────────────────────────────
print("[1] google-genai import")
try:
    from google import genai
    from google.genai import types
    ok("google-genai imported")
except Exception as e:
    fail("google-genai import", e)
    sys.exit(1)

# ── Test 2: Gemini client init ─────────────────────────────────────────────
print("[2] Gemini client init")
try:
    client = genai.Client(api_key=API_KEY, http_options={"api_version": "v1beta"})
    ok("Client created")
except Exception as e:
    fail("Client init", e)
    sys.exit(1)

# ── Test 3: Open-Meteo API ─────────────────────────────────────────────────
print("[3] Open-Meteo Air Quality API")
async def test_aq():
    import httpx
    try:
        async with httpx.AsyncClient(timeout=12) as c:
            r = await c.get(
                "https://air-quality-api.open-meteo.com/v1/air-quality",
                params={
                    "latitude": 8.5241, "longitude": 76.9366,
                    "current": "pm2_5,pm10,nitrogen_dioxide,ozone",
                    "timezone": "auto",
                }
            )
        if r.status_code == 200:
            data = r.json()
            curr = data.get("current", {})
            ok(f"Open-Meteo OK — PM2.5={curr.get('pm2_5')} PM10={curr.get('pm10')} NO2={curr.get('nitrogen_dioxide')} O3={curr.get('ozone')}")
            return curr
        else:
            fail(f"Open-Meteo HTTP {r.status_code}", r.text[:200])
    except Exception as e:
        fail("Open-Meteo request", e)
    return {}

air_data = asyncio.run(test_aq())

# ── Test 4: Nominatim reverse geocode ─────────────────────────────────────
print("[4] Nominatim reverse geocode")
async def test_geo():
    import httpx
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": 8.5241, "lon": 76.9366, "format": "json", "zoom": 14},
                headers={"User-Agent": "BreatheWise-AI/1.0 (education project)"},
            )
        d = r.json()
        addr = d.get("address", {})
        city  = addr.get("city") or addr.get("town") or addr.get("municipality", "?")
        state = addr.get("state", "?")
        ok(f"Geocode OK — {city}, {state}, {addr.get('country','?')}")
        return d
    except Exception as e:
        fail("Nominatim geocode", e)
    return {}

asyncio.run(test_geo())

# ── Test 5: air_quality module ─────────────────────────────────────────────
print("[5] air_quality.fetch_air_quality module")
async def test_aq_module():
    sys.path.insert(0, ".")
    try:
        from app.air_quality import fetch_air_quality
        result = await fetch_air_quality(8.5241, 76.9366)
        place = result.get("place", {})
        ok(
            f"Module OK — {place.get('readable_name','?')} | "
            f"PM2.5 AQI={result.get('pm25_us_aqi_estimate')} {result.get('pm25_emoji','')} "
            f"| Overall={result.get('overall_aqi_estimate')} {result.get('overall_emoji','')}"
        )
    except Exception as e:
        fail("air_quality module", e)

asyncio.run(test_aq_module())

# ── Test 6: Gemini generate_content ───────────────────────────────────────
print("[6] Gemini API — generate_content (live call)")
async def test_gemini():
    try:
        response = await client.aio.models.generate_content(
            model=MODEL,
            contents="In ONE sentence, what is PM2.5? (Answer only, no preamble.)",
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=80,
            ),
        )
        text = (response.text or "").strip()
        if text:
            ok(f"Gemini response: {text[:120]}")
        else:
            fail("Gemini returned empty text")
    except Exception as e:
        err = str(e)
        if "RESOURCE_EXHAUSTED" in err or "429" in err:
            print(f"  ⚠️  QUOTA EXHAUSTED (429) — Gemini free tier limit hit. Fallback mode will activate in app.")
            print(f"      Retry after: check https://aistudio.google.com — quota resets daily.")
        else:
            fail("Gemini API call", err[:300])

asyncio.run(test_gemini())

# ── Test 7: agent module ───────────────────────────────────────────────────
print("[7] agent.generate_answer (full pipeline)")
async def test_agent():
    try:
        from app.agent import generate_answer
        answer, provider = await generate_answer(
            message="Is the air quality good right now?",
            air={
                "pm2_5": 32.1, "pm10": 36.3, "nitrogen_dioxide": 3.0, "ozone": 166.0,
                "pm25_us_aqi_estimate": 94, "pm25_category": "Moderate", "pm25_emoji": "🟡",
                "pm10_us_aqi_estimate": 33, "pm10_category": "Good", "pm10_emoji": "🟢",
                "no2_category": "Low", "no2_emoji": "🟢",
                "o3_category": "High", "o3_emoji": "🟠",
                "overall_aqi_estimate": 94, "overall_category": "Moderate", "overall_emoji": "🟡",
                "overall_health_note": "Acceptable; unusually sensitive people may be affected.",
                "timestamp": "2024-11-20T12:00",
                "place": {"readable_name": "Kesavadasapuram, Thiruvananthapuram, India",
                          "city": "Thiruvananthapuram", "state": "Kerala", "country": "India"},
            },
            history=[],
            language="English",
        )
        ok(f"Provider: {provider} | Answer length: {len(answer)} chars")
        print()
        print("  ── Sample answer (first 500 chars) ──")
        print("  " + answer[:500].replace("\n", "\n  "))
    except Exception as e:
        fail("agent.generate_answer", e)

asyncio.run(test_agent())

# ── Summary ────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print(f"Results: {TESTS_PASSED} passed, {TESTS_FAILED} failed")
print("=" * 60)
