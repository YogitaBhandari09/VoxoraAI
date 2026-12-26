import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import date
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.agent.graph import knowledge_index
from backend.app.core.config import RAG_TOP_K, get_live_settings
from backend.app.database.db import SessionLocal
from backend.app.services import conversation_state
from backend.app.services.live_sessions import (
    LiveCall,
    LiveCallError,
    LiveCallLimitError,
    canonical_arguments_hash,
)
from backend.app.services.reservation_service import (
    cancel_reservation,
    check_availability,
    create_reservation,
    get_reservation,
    modify_reservation,
)


LOGGER = logging.getLogger("resortvoice.live.tools")
ROOM_CATEGORIES = ("Deluxe Garden", "Premium Pool", "Family Suite", "Royal Villa")
_ROOM_LOOKUP = {name.lower(): name for name in ROOM_CATEGORIES}


class UnknownLiveToolError(LiveCallError):
    def __init__(self, name: str):
        super().__init__(403, f"Tool '{name}' is not available on this call.", "tool_not_allowed")


class ToolArgumentsError(LiveCallError):
    def __init__(self, detail: str):
        super().__init__(422, detail, "invalid_tool_arguments")


class _StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _validate_contact_number(value: str) -> str:
    cleaned = value.strip()
    if not re.fullmatch(r"[+\d][\d\s\-()]{5,39}", cleaned):
        raise ValueError("contact_number must contain 6 to 40 phone characters.")
    if sum(1 for char in cleaned if char.isdigit()) < 6:
        raise ValueError("contact_number must contain at least 6 digits.")
    return cleaned


def _validate_category(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    category = _ROOM_LOOKUP.get(cleaned.lower())
    if category is None:
        raise ValueError("room_category must be one of: " + ", ".join(ROOM_CATEGORIES))
    return category


def _validate_booking_reference(value: str) -> str:
    cleaned = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{2,19}", cleaned):
        raise ValueError("booking_reference must be 2 to 20 letters, digits or hyphens.")
    return cleaned


def _validate_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value.strip())
    except (AttributeError, ValueError) as error:
        raise ValueError("Dates must use YYYY-MM-DD format.") from error


class SearchHotelInformationArgs(_StrictArgs):
    query: str = Field(min_length=1, max_length=500)

    @field_validator("query")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty.")
        return cleaned


class CheckRoomAvailabilityArgs(_StrictArgs):
    check_in: date
    check_out: date
    guests: int = Field(ge=1, le=20)
    room_category: str | None = None

    @field_validator("check_in", "check_out", mode="before")
    @classmethod
    def _date_from_iso(cls, value: Any) -> date:
        if isinstance(value, date):
            return value
        return _validate_iso_date(str(value))

    @field_validator("room_category")
    @classmethod
    def _category(cls, value: str | None) -> str | None:
        return _validate_category(value)


class GetReservationDetailsArgs(_StrictArgs):
    booking_reference: str = Field(min_length=1, max_length=20)
    contact_number: str = Field(min_length=6, max_length=40)

    @field_validator("booking_reference")
    @classmethod
    def _reference(cls, value: str) -> str:
        return _validate_booking_reference(value)

    @field_validator("contact_number")
    @classmethod
    def _contact(cls, value: str) -> str:
        return _validate_contact_number(value)


class PrepareReservationArgs(_StrictArgs):
    guest_name: str = Field(min_length=1, max_length=120)
    contact_number: str = Field(min_length=6, max_length=40)
    email: str | None = Field(default=None, max_length=180)
    room_category: str
    check_in: date
    check_out: date
    adult_count: int = Field(ge=1, le=20)
    child_count: int = Field(default=0, ge=0, le=10)

    @field_validator("guest_name")
    @classmethod
    def _name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("guest_name must not be empty.")
        return cleaned

    @field_validator("contact_number")
    @classmethod
    def _contact(cls, value: str) -> str:
        return _validate_contact_number(value)

    @field_validator("email")
    @classmethod
    def _email(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        cleaned = value.strip()
        if not re.fullmatch(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", cleaned):
            raise ValueError("email must be a valid email address.")
        return cleaned

    @field_validator("room_category")
    @classmethod
    def _category(cls, value: str) -> str:
        category = _validate_category(value)
        if category is None:
            raise ValueError("room_category is required.")
        return category

    @field_validator("check_in", "check_out", mode="before")
    @classmethod
    def _date_from_iso(cls, value: Any) -> date:
        if isinstance(value, date):
            return value
        return _validate_iso_date(str(value))


class PrepareModificationArgs(_StrictArgs):
    booking_reference: str = Field(min_length=1, max_length=20)
    contact_number: str = Field(min_length=6, max_length=40)
    check_in: date | None = None
    check_out: date | None = None
    adult_count: int | None = Field(default=None, ge=1, le=20)
    child_count: int | None = Field(default=None, ge=0, le=10)
    room_category: str | None = None

    @field_validator("booking_reference")
    @classmethod
    def _reference(cls, value: str) -> str:
        return _validate_booking_reference(value)

    @field_validator("contact_number")
    @classmethod
    def _contact(cls, value: str) -> str:
        return _validate_contact_number(value)

    @field_validator("check_in", "check_out", mode="before")
    @classmethod
    def _date_from_iso(cls, value: Any) -> date | None:
        if value is None or value == "":
            return None
        if isinstance(value, date):
            return value
        return _validate_iso_date(str(value))

    @field_validator("room_category")
    @classmethod
    def _category(cls, value: str | None) -> str | None:
        return _validate_category(value)


class PrepareCancellationArgs(_StrictArgs):
    booking_reference: str = Field(min_length=1, max_length=20)
    contact_number: str = Field(min_length=6, max_length=40)

    @field_validator("booking_reference")
    @classmethod
    def _reference(cls, value: str) -> str:
        return _validate_booking_reference(value)

    @field_validator("contact_number")
    @classmethod
    def _contact(cls, value: str) -> str:
        return _validate_contact_number(value)


class ConfirmActionArgs(_StrictArgs):
    confirmation_id: str = Field(min_length=8, max_length=128)
    guest_confirmed: bool

    @field_validator("confirmation_id")
    @classmethod
    def _confirmation(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.fullmatch(r"conf_[A-Za-z0-9_-]{8,120}", cleaned):
            raise ValueError("confirmation_id is invalid.")
        return cleaned


class RequestHumanAssistanceArgs(_StrictArgs):
    reason: str | None = Field(default=None, max_length=300)


TOOL_ARG_MODELS: dict[str, type[_StrictArgs]] = {
    "search_hotel_information": SearchHotelInformationArgs,
    "check_room_availability": CheckRoomAvailabilityArgs,
    "get_reservation_details": GetReservationDetailsArgs,
    "prepare_reservation": PrepareReservationArgs,
    "confirm_reservation": ConfirmActionArgs,
    "prepare_reservation_modification": PrepareModificationArgs,
    "confirm_reservation_modification": ConfirmActionArgs,
    "prepare_reservation_cancellation": PrepareCancellationArgs,
    "confirm_reservation_cancellation": ConfirmActionArgs,
    "request_human_assistance": RequestHumanAssistanceArgs,
}

CONFIRM_ACTIONS = {
    "confirm_reservation": "create",
    "confirm_reservation_modification": "modify",
    "confirm_reservation_cancellation": "cancel",
}


def _parameters_with_optional(
    required: dict[str, dict], optional: dict[str, dict] | None = None
) -> dict:
    properties = {**required, **(optional or {})}
    return {
        "type": "object",
        "properties": properties,
        "required": list(required.keys()),
        "additionalProperties": False,
    }


_DATE_SCHEMA = {"type": "string", "description": "Date in YYYY-MM-DD format."}
_CONTACT_SCHEMA = {
    "type": "string",
    "description": "Guest contact phone number used to verify the reservation.",
}

TOOL_DECLARATIONS: list[dict] = [
    {
        "type": "function",
        "name": "search_hotel_information",
        "description": (
            "Search the verified hotel knowledge base for check-in/out times, "
            "facilities, dining, location, directions, policies, services and "
            "other hotel information. Use this before answering factual hotel questions."
        ),
        "parameters": _parameters_with_optional(
            {"query": {"type": "string", "description": "Specific hotel question to look up."}}
        ),
    },
    {
        "type": "function",
        "name": "check_room_availability",
        "description": (
            "Check live room availability and nightly rates in the reservation database. "
            "Use exact dates and guest count; never invent availability or prices."
        ),
        "parameters": _parameters_with_optional(
            {
                "check_in": _DATE_SCHEMA,
                "check_out": _DATE_SCHEMA,
                "guests": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            {
                "room_category": {
                    "type": "string",
                    "enum": list(ROOM_CATEGORIES),
                    "description": "Optional preferred room category.",
                }
            },
        ),
    },
    {
        "type": "function",
        "name": "get_reservation_details",
        "description": (
            "Repeat details of an existing simulated reservation after verifying "
            "the booking reference and contact number belong together."
        ),
        "parameters": _parameters_with_optional(
            {
                "booking_reference": {"type": "string"},
                "contact_number": _CONTACT_SCHEMA,
            }
        ),
    },
    {
        "type": "function",
        "name": "prepare_reservation",
        "description": (
            "Validate details and check availability for a simulated reservation. "
            "This does NOT save anything. It returns a preview and confirmation_id; "
            "read the preview to the guest and call confirm_reservation only after "
            "the guest explicitly confirms."
        ),
        "parameters": _parameters_with_optional(
            {
                "guest_name": {"type": "string"},
                "contact_number": _CONTACT_SCHEMA,
                "room_category": {"type": "string", "enum": list(ROOM_CATEGORIES)},
                "check_in": _DATE_SCHEMA,
                "check_out": _DATE_SCHEMA,
                "adult_count": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            {
                "email": {"type": "string", "description": "Optional guest email."},
                "child_count": {"type": "integer", "minimum": 0, "maximum": 10},
            },
        ),
    },
    {
        "type": "function",
        "name": "confirm_reservation",
        "description": (
            "Persist a simulated reservation prepared earlier. Set guest_confirmed "
            "to true ONLY after the guest explicitly confirms the preview. This "
            "creates a simulated booking in the demo database, not a real hotel booking."
        ),
        "parameters": _parameters_with_optional(
            {
                "confirmation_id": {"type": "string"},
                "guest_confirmed": {"type": "boolean"},
            }
        ),
    },
    {
        "type": "function",
        "name": "prepare_reservation_modification",
        "description": (
            "Verify the guest's identity and preview changes to an existing simulated "
            "reservation. Does not save changes. Requires booking_reference and the "
            "matching contact_number; returns a confirmation_id for explicit confirmation."
        ),
        "parameters": _parameters_with_optional(
            {
                "booking_reference": {"type": "string"},
                "contact_number": _CONTACT_SCHEMA,
            },
            {
                "check_in": _DATE_SCHEMA,
                "check_out": _DATE_SCHEMA,
                "adult_count": {"type": "integer", "minimum": 1, "maximum": 20},
                "child_count": {"type": "integer", "minimum": 0, "maximum": 10},
                "room_category": {"type": "string", "enum": list(ROOM_CATEGORIES)},
            },
        ),
    },
    {
        "type": "function",
        "name": "confirm_reservation_modification",
        "description": (
            "Apply a prepared reservation modification. Set guest_confirmed to true "
            "only after the guest explicitly confirms the modification summary."
        ),
        "parameters": _parameters_with_optional(
            {
                "confirmation_id": {"type": "string"},
                "guest_confirmed": {"type": "boolean"},
            }
        ),
    },
    {
        "type": "function",
        "name": "prepare_reservation_cancellation",
        "description": (
            "Verify the guest's identity using booking reference and contact number "
            "and preview cancellation of a simulated reservation. Does not cancel yet."
        ),
        "parameters": _parameters_with_optional(
            {
                "booking_reference": {"type": "string"},
                "contact_number": _CONTACT_SCHEMA,
            }
        ),
    },
    {
        "type": "function",
        "name": "confirm_reservation_cancellation",
        "description": (
            "Cancel a prepared simulated reservation. Set guest_confirmed to true "
            "only after the guest explicitly confirms they want to cancel."
        ),
        "parameters": _parameters_with_optional(
            {
                "confirmation_id": {"type": "string"},
                "guest_confirmed": {"type": "boolean"},
            }
        ),
    },
    {
        "type": "function",
        "name": "request_human_assistance",
        "description": (
            "Use when the guest asks for a human, manager, complaint or something "
            "outside the receptionist's tools. Never claim a transfer or callback "
            "was made; report honestly that this demo cannot transfer calls."
        ),
        "parameters": _parameters_with_optional(
            {},
            {"reason": {"type": "string", "description": "Brief reason for assistance."}},
        ),
    },
]


class LiveToolState(TypedDict, total=False):
    tool_name: str
    arguments: dict[str, Any]
    pending_action: dict[str, Any] | None
    session_id: str
    result: dict[str, Any]
    is_error: bool
    pending_payload: dict[str, Any] | None
    pending_action_type: str | None


def _as_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _mask_contact(contact_number: str) -> str:
    digits = re.sub(r"\D", "", contact_number)
    return "ending " + digits[-4:] if len(digits) >= 4 else "on file"


def _node_search_hotel_information(state: LiveToolState) -> LiveToolState:
    started = time.perf_counter()
    query = str(state["arguments"].get("query", "")).strip()
    matches = knowledge_index.retrieve(query, limit=RAG_TOP_K)
    items = []
    for item in matches[:3]:
        text = str(item.get("text", "")).strip()
        if len(text) > 900:
            text = text[:897] + "..."
        if text:
            items.append({"source": item.get("source", "knowledge"), "text": text})
    result: dict[str, Any] = {
        "ok": True,
        "query": query,
        "matches": items,
        "message": (
            "Use only these verified hotel knowledge excerpts to answer."
            if items
            else "No matching hotel information was found in the verified knowledge base."
        ),
    }
    LOGGER.info(
        "timing stage=live_tool_rag duration_ms=%d matches=%d",
        round((time.perf_counter() - started) * 1000),
        len(items),
    )
    return {"result": result, "is_error": False}


def _node_check_room_availability(state: LiveToolState) -> LiveToolState:
    started = time.perf_counter()
    args = state["arguments"]
    with SessionLocal() as db:
        options = check_availability(
            db,
            _as_date(args["check_in"]),
            _as_date(args["check_out"]),
            int(args["guests"]),
            args.get("room_category"),
        )
    LOGGER.info(
        "timing stage=live_tool_availability duration_ms=%d options=%d",
        round((time.perf_counter() - started) * 1000),
        len(options),
    )
    return {
        "result": {
            "ok": True,
            "available": bool(options),
            "options": options,
            "currency": "INR",
            "simulated": True,
            "message": (
                "These are live options from the reservation database."
                if options
                else "No room category can accommodate those dates and guests."
            ),
        },
        "is_error": False,
    }


def _node_get_reservation_details(state: LiveToolState) -> LiveToolState:
    args = state["arguments"]
    with SessionLocal() as db:
        details = get_reservation(
            db, args["booking_reference"], args["contact_number"]
        )
    return {
        "result": {
            "ok": True,
            "reservation": details,
            "simulated": True,
            "message": "Reservation verified and retrieved.",
        },
        "is_error": False,
    }


def _node_prepare_reservation(state: LiveToolState) -> LiveToolState:
    args = state["arguments"]
    check_in = _as_date(args["check_in"])
    check_out = _as_date(args["check_out"])
    adults = int(args["adult_count"])
    children = int(args.get("child_count") or 0)
    with SessionLocal() as db:
        options = check_availability(
            db,
            check_in,
            check_out,
            adults + children,
            args["room_category"],
        )
    if not options:
        return {
            "result": {
                "ok": False,
                "error": "No room of that category is available for the selected dates and guests.",
                "simulated": True,
            },
            "is_error": True,
        }
    quote = options[0]
    nights = quote["night_count"]
    payload = {
        "guest_name": args["guest_name"],
        "contact_number": args["contact_number"],
        "email": args.get("email"),
        "room_category": args["room_category"],
        "check_in": check_in,
        "check_out": check_out,
        "adult_count": adults,
        "child_count": children,
    }
    preview = {
        "guest_name": args["guest_name"],
        "contact_on_file": _mask_contact(args["contact_number"]),
        "room_category": args["room_category"],
        "check_in": check_in.isoformat(),
        "check_out": check_out.isoformat(),
        "adults": adults,
        "children": children,
        "nights": nights,
        "nightly_rate": quote["nightly_rate"],
        "estimated_total": quote["estimated_total"],
        "currency": "INR",
        "simulated": True,
    }
    return {
        "result": {
            "ok": True,
            "status": "awaiting_confirmation",
            "committed": False,
            "preview": preview,
            "requires_explicit_confirmation": True,
            "message": (
                "Nothing has been saved. Read this preview to the guest, ask them "
                "to explicitly confirm, then call confirm_reservation with this "
                "confirmation_id and guest_confirmed=true only if they agree."
            ),
        },
        "is_error": False,
        "pending_payload": payload,
        "pending_action_type": "create",
    }


def _node_prepare_reservation_modification(state: LiveToolState) -> LiveToolState:
    args = state["arguments"]
    with SessionLocal() as db:
        current = get_reservation(
            db, args["booking_reference"], args["contact_number"]
        )
        if current["status"] == "cancelled":
            return {
                "result": {
                    "ok": False,
                    "error": "A cancelled reservation cannot be modified.",
                },
                "is_error": True,
            }
        old_check_in = date.fromisoformat(current["check_in"])
        old_check_out = date.fromisoformat(current["check_out"])
        new_check_in = _as_date(args["check_in"]) if args.get("check_in") else old_check_in
        new_check_out = (
            _as_date(args["check_out"]) if args.get("check_out") else old_check_out
        )
        new_adults = int(args.get("adult_count") or current["adult_count"])
        new_children = (
            int(args["child_count"])
            if args.get("child_count") is not None
            else int(current["child_count"])
        )
        new_category = args.get("room_category") or current["room_category"]
        if (
            new_check_in == old_check_in
            and new_check_out == old_check_out
            and new_adults == current["adult_count"]
            and new_children == current["child_count"]
            and new_category == current["room_category"]
        ):
            return {
                "result": {
                    "ok": False,
                    "error": "No changes were provided for this reservation.",
                },
                "is_error": True,
            }
        options = check_availability(
            db,
            new_check_in,
            new_check_out,
            new_adults + new_children,
            new_category,
            exclude_booking_reference=current["booking_reference"],
        )
    if not options:
        return {
            "result": {
                "ok": False,
                "error": "The requested modification is not available for those dates and guests.",
            },
            "is_error": True,
        }
    quote = options[0]
    payload = {
        "booking_reference": current["booking_reference"],
        "contact_number": args["contact_number"],
        "check_in": new_check_in,
        "check_out": new_check_out,
        "adult_count": new_adults,
        "child_count": new_children,
        "room_category": new_category,
        "confirmed": True,
    }
    preview = {
        "booking_reference": current["booking_reference"],
        "previous": {
            "room_category": current["room_category"],
            "check_in": current["check_in"],
            "check_out": current["check_out"],
            "adults": current["adult_count"],
            "children": current["child_count"],
            "estimated_amount": current["estimated_amount"],
        },
        "requested": {
            "room_category": new_category,
            "check_in": new_check_in.isoformat(),
            "check_out": new_check_out.isoformat(),
            "adults": new_adults,
            "children": new_children,
            "estimated_amount": quote["estimated_total"],
            "nightly_rate": quote["nightly_rate"],
            "nights": quote["night_count"],
            "currency": "INR",
        },
        "simulated": True,
    }
    return {
        "result": {
            "ok": True,
            "status": "awaiting_confirmation",
            "committed": False,
            "preview": preview,
            "requires_explicit_confirmation": True,
            "message": (
                "Identity verified and modification is available. Nothing has been "
                "changed. Read the before/after summary to the guest, ask for explicit "
                "confirmation, then call confirm_reservation_modification only if they agree."
            ),
        },
        "is_error": False,
        "pending_payload": payload,
        "pending_action_type": "modify",
    }


def _node_prepare_reservation_cancellation(state: LiveToolState) -> LiveToolState:
    args = state["arguments"]
    with SessionLocal() as db:
        current = get_reservation(
            db, args["booking_reference"], args["contact_number"]
        )
    if current["status"] == "cancelled":
        return {
            "result": {
                "ok": True,
                "status": "already_cancelled",
                "committed": False,
                "reservation": current,
                "message": "This simulated reservation is already cancelled; no further action is needed.",
            },
            "is_error": False,
        }
    payload = {
        "booking_reference": current["booking_reference"],
        "contact_number": args["contact_number"],
    }
    return {
        "result": {
            "ok": True,
            "status": "awaiting_confirmation",
            "committed": False,
            "reservation": current,
            "requires_explicit_confirmation": True,
            "message": (
                "Identity verified. Nothing has been cancelled. Ask the guest to "
                "explicitly confirm cancellation, then call "
                "confirm_reservation_cancellation only if they agree."
            ),
        },
        "is_error": False,
        "pending_payload": payload,
        "pending_action_type": "cancel",
    }


def _confirmation_gate(state: LiveToolState, expected_type: str) -> dict | None:
    pending = state.get("pending_action")
    if not pending:
        return {
            "ok": False,
            "error": "Confirmation request was not found or has expired. Prepare the action again.",
        }
    if pending.get("action_type") != expected_type:
        return {
            "ok": False,
            "error": "This confirmation does not match the requested action.",
        }
    if state["arguments"].get("guest_confirmed") is not True:
        return {
            "ok": True,
            "status": "awaiting_confirmation",
            "committed": False,
            "message": (
                "Explicit guest confirmation is required. Nothing was changed. "
                "Ask the guest to confirm, then call this tool with guest_confirmed=true."
            ),
        }
    return None


def _node_confirm_reservation(state: LiveToolState) -> LiveToolState:
    gate = _confirmation_gate(state, "create")
    if gate is not None:
        return {"result": gate, "is_error": gate.get("ok") is False}
    payload = dict(state["pending_action"]["payload"])
    try:
        with SessionLocal() as db:
            booking = create_reservation(db, payload)
    except (ValueError, LookupError) as error:
        return {
            "result": {"ok": False, "committed": False, "error": str(error)},
            "is_error": True,
        }
    conversation_state.set_guest_information_fields(
        state.get("session_id", ""),
        {
            "guest_name": payload.get("guest_name"),
            "contact_number": payload.get("contact_number"),
            "room_category": payload.get("room_category"),
            "check_in": str(payload.get("check_in")),
            "check_out": str(payload.get("check_out")),
            "adult_count": payload.get("adult_count"),
            "child_count": payload.get("child_count", 0),
        },
    )
    return {
        "result": {
            "ok": True,
            "status": "confirmed",
            "committed": True,
            "reservation": booking,
            "simulated": True,
            "message": (
                "Simulated reservation confirmed. Read the booking reference and "
                "details to the guest and make clear no real hotel booking was made."
            ),
        },
        "is_error": False,
    }


def _node_confirm_reservation_modification(state: LiveToolState) -> LiveToolState:
    gate = _confirmation_gate(state, "modify")
    if gate is not None:
        return {"result": gate, "is_error": gate.get("ok") is False}
    payload = dict(state["pending_action"]["payload"])
    payload["confirmed"] = True
    try:
        with SessionLocal() as db:
            booking = modify_reservation(db, payload)
    except (ValueError, LookupError) as error:
        return {
            "result": {"ok": False, "committed": False, "error": str(error)},
            "is_error": True,
        }
    return {
        "result": {
            "ok": True,
            "status": "modified",
            "committed": True,
            "reservation": booking,
            "simulated": True,
            "message": "Simulated reservation modified. Read the updated details to the guest.",
        },
        "is_error": False,
    }


def _node_confirm_reservation_cancellation(state: LiveToolState) -> LiveToolState:
    gate = _confirmation_gate(state, "cancel")
    if gate is not None:
        return {"result": gate, "is_error": gate.get("ok") is False}
    payload = dict(state["pending_action"]["payload"])
    try:
        with SessionLocal() as db:
            booking = cancel_reservation(
                db,
                payload["booking_reference"],
                payload["contact_number"],
                confirmed=True,
            )
    except (ValueError, LookupError) as error:
        return {
            "result": {"ok": False, "committed": False, "error": str(error)},
            "is_error": True,
        }
    return {
        "result": {
            "ok": True,
            "status": "cancelled",
            "committed": True,
            "reservation": booking,
            "simulated": True,
            "message": "Simulated reservation cancelled. Confirm the cancellation to the guest.",
        },
        "is_error": False,
    }


def _node_request_human_assistance(state: LiveToolState) -> LiveToolState:
    reason = str(state["arguments"].get("reason") or "").strip()
    return {
        "result": {
            "ok": True,
            "transfer_available": False,
            "message": (
                "This demo cannot transfer a call, page a colleague, or contact the "
                "front desk on your behalf. Be honest about that. Ask the guest to "
                "speak with the front desk in person or use the text chat for "
                "non-urgent help; I can still answer routine hotel questions."
                + (f" Guest reason: {reason}" if reason else "")
            ),
        },
        "is_error": False,
    }


_NODE_BY_TOOL = {
    "search_hotel_information": _node_search_hotel_information,
    "check_room_availability": _node_check_room_availability,
    "get_reservation_details": _node_get_reservation_details,
    "prepare_reservation": _node_prepare_reservation,
    "confirm_reservation": _node_confirm_reservation,
    "prepare_reservation_modification": _node_prepare_reservation_modification,
    "confirm_reservation_modification": _node_confirm_reservation_modification,
    "prepare_reservation_cancellation": _node_prepare_reservation_cancellation,
    "confirm_reservation_cancellation": _node_confirm_reservation_cancellation,
    "request_human_assistance": _node_request_human_assistance,
}


def _node_unknown_tool(state: LiveToolState) -> LiveToolState:
    return {
        "result": {"ok": False, "error": "This tool is not available."},
        "is_error": True,
    }


def build_live_tool_graph():
    graph = StateGraph(LiveToolState)
    graph.add_node("unknown_tool", _node_unknown_tool)
    for name, handler in _NODE_BY_TOOL.items():
        graph.add_node(name, handler)

    def route_tool(state: LiveToolState) -> str:
        name = state.get("tool_name", "")
        return name if name in _NODE_BY_TOOL else "unknown_tool"

    graph.add_conditional_edges(
        START,
        route_tool,
        {name: name for name in _NODE_BY_TOOL} | {"unknown_tool": "unknown_tool"},
    )
    for name in _NODE_BY_TOOL:
        graph.add_edge(name, END)
    graph.add_edge("unknown_tool", END)
    return graph.compile()


live_tool_graph = build_live_tool_graph()


@dataclass
class LiveToolExecution:
    tool_call_id: str
    name: str
    result: dict
    is_error: bool
    duration_ms: int
    cached: bool


def execute_live_tool(
    call: LiveCall,
    tool_name: str,
    tool_call_id: str,
    raw_arguments: dict | None,
) -> LiveToolExecution:
    if tool_name not in TOOL_ARG_MODELS:
        raise UnknownLiveToolError(tool_name)
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", tool_call_id or ""):
        raise ToolArgumentsError("tool_call_id is invalid.")
    if raw_arguments is None:
        raw_arguments = {}
    if not isinstance(raw_arguments, dict):
        raise ToolArgumentsError("Tool arguments must be a JSON object.")

    started = time.perf_counter()
    settings = get_live_settings()
    try:
        parsed = TOOL_ARG_MODELS[tool_name](**raw_arguments)
    except Exception as error:
        detail = "Invalid tool arguments."
        errors = getattr(error, "errors", None)
        if callable(errors):
            try:
                first = errors()[0]
                location = ".".join(str(part) for part in first.get("loc", ()))
                detail = (
                    f"Invalid arguments{(' for ' + location) if location else ''}: "
                    f"{first.get('msg', 'invalid value')}"
                )
            except Exception:
                pass
        raise ToolArgumentsError(detail) from error

    arguments = parsed.model_dump(exclude_none=True)
    arguments_hash = canonical_arguments_hash(arguments)

    with call.tool_lock:
        cached = call.cache_lookup(tool_call_id, tool_name, arguments_hash)
        if cached is not None:
            return LiveToolExecution(
                tool_call_id=tool_call_id,
                name=tool_name,
                result=cached["result"],
                is_error=bool(cached["is_error"]),
                duration_ms=0,
                cached=True,
            )
        if call.tool_calls >= settings.max_tool_calls:
            raise LiveCallLimitError(
                "This call has reached its tool-call limit.",
                429,
                "tool_call_limit",
            )

        pending_action = None
        confirmation_to_consume = None
        result: dict | None = None
        is_error = False

        if tool_name in CONFIRM_ACTIONS:
            expected_type = CONFIRM_ACTIONS[tool_name]
            pending = call.get_confirmation(arguments["confirmation_id"])
            if pending is None:
                result = {
                    "ok": False,
                    "error": "Confirmation request was not found or has expired. Prepare the action again.",
                }
                is_error = True
            elif pending.action_type != expected_type:
                result = {
                    "ok": False,
                    "error": "This confirmation does not match the requested action.",
                }
                is_error = True
            else:
                pending_action = {
                    "action_type": pending.action_type,
                    "payload": pending.payload,
                }
                if arguments.get("guest_confirmed") is True:
                    confirmation_to_consume = arguments["confirmation_id"]

        graph_started = time.perf_counter()
        graph_state: LiveToolState | None = None
        if result is None:
            try:
                graph_state = live_tool_graph.invoke(
                    {
                        "tool_name": tool_name,
                        "arguments": arguments,
                        "pending_action": pending_action,
                        "session_id": call.session_id,
                    }
                )
                result = graph_state.get("result") or {
                    "ok": False,
                    "error": "The hotel service returned no result.",
                }
                is_error = bool(graph_state.get("is_error"))
            except (LookupError, ValueError) as error:
                # Reservation/validation errors carry safe, guest-facing messages.
                result = {
                    "ok": False,
                    "committed": False,
                    "error": str(error),
                }
                is_error = True
            except Exception as error:
                LOGGER.warning(
                    "live_tool_failed call_id=%s tool_call_id=%s tool=%s error_type=%s",
                    call.call_id,
                    tool_call_id,
                    tool_name,
                    type(error).__name__,
                )
                result = {
                    "ok": False,
                    "error": "The hotel service could not complete that request.",
                }
                is_error = True
        graph_ms = round((time.perf_counter() - graph_started) * 1000)

        if (
            result.get("ok")
            and graph_state is not None
            and graph_state.get("pending_payload") is not None
            and graph_state.get("pending_action_type")
        ):
            confirmation_id = call.create_confirmation(
                graph_state["pending_action_type"],
                graph_state["pending_payload"],
                settings.confirmation_ttl_seconds,
            )
            result["confirmation_id"] = confirmation_id
            result["confirmation_expires_in_seconds"] = settings.confirmation_ttl_seconds

        if confirmation_to_consume and result.get("committed") is True:
            call.consume_confirmation(confirmation_to_consume)

        serializable_result = json.loads(json.dumps(result, default=str))
        call.tool_calls += 1
        response = {
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "result": serializable_result,
            "is_error": bool(is_error),
        }
        call.cache_store(tool_call_id, tool_name, arguments_hash, response)
        duration_ms = round((time.perf_counter() - started) * 1000)
        LOGGER.info(
            "timing stage=live_tool call_id=%s tool_call_id=%s tool=%s "
            "is_error=%s cached=false langgraph_ms=%d duration_ms=%d",
            call.call_id,
            tool_call_id,
            tool_name,
            str(bool(is_error)).lower(),
            graph_ms,
            duration_ms,
        )
        return LiveToolExecution(
            tool_call_id=tool_call_id,
            name=tool_name,
            result=serializable_result,
            is_error=bool(is_error),
            duration_ms=duration_ms,
            cached=False,
        )


__all__ = [
    "TOOL_DECLARATIONS",
    "TOOL_ARG_MODELS",
    "CONFIRM_ACTIONS",
    "build_live_tool_graph",
    "execute_live_tool",
    "LiveToolExecution",
    "UnknownLiveToolError",
    "ToolArgumentsError",
]
