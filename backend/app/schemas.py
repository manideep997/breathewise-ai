from pydantic import BaseModel, Field
from typing import Optional

class Location(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    city: Optional[str] = None

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    location: Optional[Location] = None
    conversation_id: Optional[str] = None
    language: str = "English"
