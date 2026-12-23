from datetime import date
from typing import Literal
from pydantic import BaseModel, Field


class StartConversationRequest(BaseModel):
    language: Literal["en", "hi"] = "en"


class MessageRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=4000)
    language: Literal["en", "hi"] = "en"


class ReservationCreateRequest(BaseModel):
    guest_name: str
    contact_number: str
    email: str | None = None
    room_category: str
    check_in: date
    check_out: date
    adult_count: int = Field(ge=1)
    child_count: int = Field(default=0, ge=0)
