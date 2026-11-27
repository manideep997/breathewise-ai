"""
Vercel Python serverless entry point for BreatheWise AI.

Vercel routes /api/* to this file and may strip the /api prefix before
calling the ASGI app. The _ApiPrefixFixer middleware adds it back when
it is missing so FastAPI routes (/api/health, /api/agent/chat …) always match.
"""
from __future__ import annotations

import os
import sys
from typing import Any

from starlette.types import ASGIApp, Receive, Scope, Send

# ── make backend package importable ──────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

# load .env for local testing (Vercel uses dashboard env-vars in production)
from dotenv import load_dotenv  # noqa: E402
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "backend", ".env"))

from app.main import app as _backend_app  # noqa: E402


class _ApiPrefixFixer:
    """
    ASGI middleware that ensures every request path starts with ``/api``.

    Vercel sometimes strips the matched prefix when routing ``/api/(.*)``
    to a Python function, so ``/api/agent/chat`` arrives as ``/agent/chat``.
    This middleware safely restores the prefix without double-adding it.
    """

    def __init__(self, inner: ASGIApp) -> None:
        self._inner = inner

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            path: str = scope.get("path", "/")
            if not path.startswith("/api"):
                fixed = "/api" + path
                scope = {**scope, "path": fixed, "raw_path": fixed.encode()}
        await self._inner(scope, receive, send)


# Vercel picks up the name ``app`` from this module.
app: Any = _ApiPrefixFixer(_backend_app)
