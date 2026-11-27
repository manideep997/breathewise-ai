"""
BreatheWise AI — Application Configuration
===========================================
Loads and validates environment variables at startup.
In production (Vercel) all values come from the dashboard env-var settings.
Locally, values are read from ``backend/.env`` via python-dotenv.
"""
from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AI provider credentials
# ---------------------------------------------------------------------------

GEMINI_API_KEY: str  = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str    = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()
OPENAI_API_KEY: str  = os.getenv("OPENAI_API_KEY", "").strip()

# ---------------------------------------------------------------------------
# CORS / origin
# ---------------------------------------------------------------------------

FRONTEND_ORIGIN: str = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173").strip()

# ---------------------------------------------------------------------------
# Startup validation
# ---------------------------------------------------------------------------

if not GEMINI_API_KEY and not OPENAI_API_KEY:
    logger.warning(
        "BreatheWise: Neither GEMINI_API_KEY nor OPENAI_API_KEY is set. "
        "The app will run in offline fallback mode."
    )
else:
    provider = "Gemini" if GEMINI_API_KEY else "OpenAI-compat"
    logger.info("BreatheWise: AI provider = %s | model = %s", provider, GEMINI_MODEL)
