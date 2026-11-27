"""
BreatheWise AI — Pydantic Request / Response Schemas
=====================================================
All models include full type annotations and docstrings for clarity.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Location(BaseModel):
    """GPS coordinates and optional city name for a point of interest."""

    latitude: float = Field(..., ge=-90.0, le=90.0,  description="Latitude in decimal degrees.")
    longitude: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees.")
    city: Optional[str] = Field(None, description="Human-readable city name (optional).")

    @field_validator("latitude", "longitude", mode="before")
    @classmethod
    def _coerce_number(cls, v: object) -> float:
        """Accept string representations from query params."""
        return float(v)  # type: ignore[arg-type]


class ChatRequest(BaseModel):
    """Payload sent by the frontend for each conversational turn."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's latest message.",
    )
    location: Optional[Location] = Field(
        None,
        description="User's GPS location (omitted when permission is denied).",
    )
    conversation_id: Optional[str] = Field(
        None,
        description="Opaque ID to maintain conversation history across turns.",
    )
    language: str = Field(
        "en",
        description="BCP-47 language tag for the preferred response language.",
    )
