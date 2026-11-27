"""
Vercel Python serverless entry point for BreatheWise AI backend.
Vercel looks for `app` (ASGI) in this file.
"""
import sys
import os

# Make the backend package importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

# Load .env manually when running locally (Vercel uses dashboard env vars)
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "backend", ".env"))

from app.main import app  # noqa: F401 — Vercel picks up `app` from this module
