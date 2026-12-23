from datetime import date
from typing import Literal
from pydantic import BaseModel, Field


class StartConversationRequest(BaseModel):
    language: Literal["en", "hi"] = "en"


class MessageRequest(BaseModel):
    session_id: str
    message: str = Field(min_length=1, max_length=4000)
    language: Literal["en", "hi"] = "en"
    voice_mode: bool = False


class ReservationCreateRequest(BaseModel):
    guest_name: str
    contact_number: str
    email: str | None = None
    room_category: str
    check_in: date
    check_out: date
    adult_count: int = Field(ge=1)
    child_count: int = Field(default=0, ge=0)


class ReservationLookupRequest(BaseModel):
    booking_reference: str = Field(min_length=1, max_length=20)
    contact_number: str = Field(min_length=6, max_length=40)


class ReservationModifyRequest(BaseModel):
    booking_reference: str = Field(min_length=1, max_length=20)
    contact_number: str = Field(min_length=6, max_length=40)
    check_in: date | None = None
    check_out: date | None = None
    adult_count: int | None = Field(default=None, ge=1)
    child_count: int | None = Field(default=None, ge=0)
    room_category: str | None = None
    confirmed: bool


class ReservationCancelRequest(BaseModel):
    booking_reference: str = Field(min_length=1, max_length=20)
    contact_number: str = Field(min_length=6, max_length=40)
    confirmed: bool
