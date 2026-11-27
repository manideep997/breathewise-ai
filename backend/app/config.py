import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL     = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "").strip()
FRONTEND_ORIGIN  = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
