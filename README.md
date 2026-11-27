# BreatheWise AI — MVP

A location-aware, domain-focused air-quality assistant with text chat, optional browser voice input/output, live air-quality retrieval, and Gemini-powered responses.

## Requirements
- Python 3.10+
- Node.js 18+
- Optional Gemini API key from Google AI Studio

## Backend
```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env`, add your Gemini API key, then:
```bash
uvicorn app.main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

## Frontend
In another terminal:
```bash
cd frontend
npm install
npm run dev
```
Open the Vite URL, usually http://localhost:5173.

## Location and voice
- Location is requested only after the first submitted question, not on page load.
- If permission is denied, the user can enter a city manually.
- Geolocation requires HTTPS in production; localhost works for development.
- Voice uses browser Web Speech APIs. Speech recognition support varies; Chrome is a good starting point. Text chat always works.
- This is a starter MVP, not a production deployment.

## Data limitations
Air quality is retrieved from Open-Meteo Air Quality API. Coverage and freshness vary. The displayed PM2.5-based US AQI estimate is for demonstration and is NOT India's CPCB AQI. Implement the official CPCB methodology and validated station data before making India-specific AQI claims. Do not interpret a gridded/model estimate as street-level truth.

The assistant does not diagnose or prescribe. Follow local public-health advisories. Quantified emission savings are intentionally not fabricated; implement a separately validated calculator before showing them.

## Before production
Add authentication, persistent database storage, rate limiting, privacy/retention controls, verified health guidance, source freshness checks, prompt-injection tests, output evaluation, and production-grade realtime voice if needed. Never expose API keys in frontend code or commit `.env`.
