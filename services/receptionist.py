import json
import re
from datetime import date
from typing import Any

from database.db import create_booking_enquiry
from services.availability_service import (
    calculate_booking_estimate,
    check_room_availability,
)
from services.gemini_service import GeminiService


REQUIRED_BOOKING_FIELDS = [
    "guest_name",
    "contact_number",
    "check_in",
    "check_out",
    "adult_count",
    "child_count",
    "room_type",
]


class Receptionist:
    def __init__(self, profile: dict[str, Any], gemini: GeminiService | None = None):
        self.profile = profile
        self.gemini = gemini or GeminiService()
        self.details: dict[str, Any] = {
            "guest_name": None,
            "contact_number": None,
            "email": None,
            "check_in": None,
            "check_out": None,
            "adult_count": None,
            "child_count": 0,
            "room_type": None,
            "special_requests": None,
            "estimated_amount": None,
        }
        self.awaiting_confirmation = False
        self.last_enquiry_id: int | None = None

    def reset(self) -> None:
        self.details = {
            "guest_name": None,
            "contact_number": None,
            "email": None,
            "check_in": None,
            "check_out": None,
            "adult_count": None,
            "child_count": 0,
            "room_type": None,
            "special_requests": None,
            "estimated_amount": None,
        }
        self.awaiting_confirmation = False
        self.last_enquiry_id = None

    def missing_booking_fields(self) -> list[str]:
        return [
            field for field in REQUIRED_BOOKING_FIELDS
            if self.details.get(field) in (None, "", [])
        ]

    def merge_details(self, new_details: dict[str, Any]) -> None:
        for key, value in new_details.items():
            if key in self.details and value not in (None, "", "null"):
                if key == "room_type":
                    value = self.normalize_room_type(str(value))
                self.details[key] = value

    def normalize_room_type(self, value: str) -> str | None:
        cleaned = re.sub(r"[^a-z ]", "", value.lower()).strip()
        for room_name in self.profile["room_categories"]:
            if room_name.lower() in cleaned or cleaned in room_name.lower():
                return room_name
        if "family" in cleaned:
            return "Family Suite"
        if "pool" in cleaned:
            return "Premium Pool"
        if "villa" in cleaned:
            return "Royal Villa"
        if "deluxe" in cleaned or "garden" in cleaned:
            return "Deluxe Garden"
        return None

    def extract_details_from_text(self, message: str) -> dict[str, Any]:
        details: dict[str, Any] = {}

        date_matches = re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", message)
        if len(date_matches) >= 1:
            details["check_in"] = date_matches[0]
        if len(date_matches) >= 2:
            details["check_out"] = date_matches[1]

        room_match = re.search(
            r"(deluxe[\s-]*garden|premium[\s-]*pool|family[\s-]*suite|royal[\s-]*villa)",
            message,
            re.I,
        )
        if room_match:
            details["room_type"] = room_match.group(1)

        adult_match = re.search(r"\b(\d+)\s*(?:adult|adults|guest|guests)\b", message, re.I)
        if adult_match:
            details["adult_count"] = int(adult_match.group(1))
        else:
            two_adults = re.search(r"\b(?:two|2)\s*(?:people|persons|guests|adults)\b", message, re.I)
            if two_adults:
                details["adult_count"] = 2

        child_match = re.search(r"\b(\d+)\s*(?:child|children|kids)\b", message, re.I)
        if child_match:
            details["child_count"] = int(child_match.group(1))

        phone_match = re.search(r"\b(?:\+91[-\s]?)?\d{10}\b", message)
        if phone_match:
            details["contact_number"] = phone_match.group(0).replace(" ", "")

        email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", message)
        if email_match:
            details["email"] = email_match.group(0)

        name_match = re.search(r"\b(?:my name is|i am|this is)\s+([A-Za-z][A-Za-z .'-]{1,39})", message, re.I)
        if name_match:
            details["guest_name"] = name_match.group(1).strip().rstrip(".,")

        return details

    def process_text(
        self,
        message: str,
        history: list[dict[str, str]],
        turn_id: str | None = None,
    ) -> str:
        message = message.strip()
        if not message:
            return "How may I assist you today?"

        if self.awaiting_confirmation:
            if re.search(r"\b(yes|confirm|submit|please save|haan|ha|ठीक|बुक)\b", message, re.I):
                if self.last_enquiry_id:
                    return "Your enquiry has already been submitted as pending and is not a confirmed reservation."
                missing = self.missing_booking_fields()
                if missing:
                    self.awaiting_confirmation = False
                    return self.ask_for_missing_fields()
                try:
                    self.details["estimated_amount"] = calculate_booking_estimate(
                        self.details["room_type"],
                        self.details["check_in"],
                        self.details["check_out"],
                        self.profile,
                    )["estimated_amount"]
                    enquiry_id = create_booking_enquiry(self.details)
                    self.last_enquiry_id = enquiry_id
                    self.awaiting_confirmation = False
                    return (
                        f"Thank you. Enquiry #{enquiry_id} has been saved with status "
                        "Pending - not a confirmed reservation. It is an enquiry only; "
                        "no booking has been confirmed."
                    )
                except (ValueError, KeyError) as exc:
                    self.awaiting_confirmation = False
                    return f"I could not save the enquiry: {exc}"
            if re.search(r"\b(no|cancel|change|edit|नहीं|रद्द)\b", message, re.I):
                self.awaiting_confirmation = False
                return "No problem. Would you like to change one detail or start a new booking enquiry?"

        extracted = self.extract_details_from_text(message)
        self.merge_details(extracted)

        booking_intent = bool(re.search(
            r"\b(book|booking|reserve|reservation|availability|availabl[eiy]|room|rooms|family|suite|villa)\b|"
            r"बुक|कमरा|रूम|उपलब्ध",
            message,
            re.I,
        ))
        if booking_intent:
            missing = self.missing_booking_fields()
            if missing:
                return self.ask_for_missing_fields()
            if not self.awaiting_confirmation:
                return self.summary_for_confirmation()

        if self.gemini.is_configured():
            prompt = self.build_response_prompt(message, history)
            try:
                ai_text = self.gemini.generate_text(prompt, turn_id=turn_id)
                if ai_text:
                    return ai_text
            except Exception as exc:
                return self.fallback_response(message, exc)
        return self.fallback_response(message)

    def build_response_prompt(self, message: str, history: list[dict[str, str]]) -> str:
        hotel_json = json.dumps(self.profile, ensure_ascii=False)
        history_json = json.dumps(history[-12:], ensure_ascii=False)
        details_json = json.dumps(self.details, ensure_ascii=False)
        return (
            "You are the warm, professional receptionist of The Palm Grove Resort. "
            "Reply in the guest's language. Use only the supplied hotel profile and deterministic "
            "availability/price rules. Never invent rates, inventory, or completed actions. "
            "Ask only one relevant follow-up question at a time. Do not collect payment card details. "
            "Before saving an enquiry, summarize it and ask for confirmation. "
            "The hotel and all profile data are fictional; its information is not for real booking confirmation.\n"
            f"HOTEL_PROFILE={hotel_json}\n"
            f"CONVERSATION_HISTORY={history_json}\n"
            f"COLLECTED_DETAILS={details_json}\n"
            f"GUEST_MESSAGE={message}\n"
            "Provide the complete natural receptionist response. If this is a booking request, "
            "collect missing details gradually."
        )

    def fallback_response(self, message: str, error: Exception | None = None) -> str:
        text = message.lower()
        greeting = re.search(r"\b(hello|hi|namaste|hey)\b|नमस्ते", text, re.I)
        if greeting:
            return (
                "Good afternoon! Welcome to The Palm Grove Resort. "
                "This is your virtual receptionist. How may I assist you today?"
            )
        if any(word in text for word in ["pool", "swimming", "स्विमिंग"]):
            return self.profile["amenities"]["swimming_pool"]
        if any(word in text for word in ["check-in", "check in", "चेक इन"]):
            return f"Check-in begins at {self.profile['check_in']}."
        if any(word in text for word in ["check-out", "check out", "चेक आउट"]):
            return f"Check-out is at {self.profile['check_out']}."
        if any(word in text for word in ["breakfast", "नाश्ता"]):
            return self.profile["amenities"]["breakfast"]
        if any(word in text for word in ["room", "rooms", "price", "कमरा", "रूम"]):
            lines = ["Our fictional demo room options are:"]
            for name, room in self.profile["room_categories"].items():
                lines.append(
                    f"{name}: INR {room['price_per_night']:,.0f} per night, "
                    f"up to {room['capacity']} guests."
                )
            lines.append("Share your check-in and check-out dates for an estimate.")
            return "\n".join(lines)
        if any(word in text for word in ["book", "booking", "availability", "बुक", "उपलब्ध"]):
            return "I can help with a booking enquiry. " + self.ask_for_missing_fields()
        if error is not None:
            return (
                "I am sorry, the online assistant is temporarily unavailable. "
                f"{self.profile['contact']['human_assistance']} "
                "You can continue by typing your hotel question."
            )
        return (
            "I do not have that detail in the resort profile. "
            f"{self.profile['contact']['human_assistance']}"
        )

    def ask_for_missing_fields(self) -> str:
        missing = self.missing_booking_fields()
        prompts = {
            "guest_name": "What name should I use for the enquiry?",
            "contact_number": "Please share a contact number.",
            "check_in": "What check-in date would you prefer?",
            "check_out": "What check-out date would you prefer?",
            "adult_count": "How many adults will stay?",
            "child_count": "How many children will stay?",
            "room_type": "Which room type would you prefer: Deluxe Garden, Premium Pool, Family Suite, or Royal Villa?",
        }
        if missing:
            return prompts[missing[0]]
        return self.summary_for_confirmation()

    def summary_for_confirmation(self) -> str:
        try:
            estimate = calculate_booking_estimate(
                self.details["room_type"],
                self.details["check_in"],
                self.details["check_out"],
                self.profile,
            )
            self.details["estimated_amount"] = estimate["estimated_amount"]
        except (ValueError, KeyError):
            return "Please check that the room type and dates are valid."

        summary = (
            "Please confirm these enquiry details:\n"
            f"- Name: {self.details['guest_name']}\n"
            f"- Contact: {self.details['contact_number']}\n"
            f"- Dates: {self.details['check_in']} to {self.details['check_out']}\n"
            f"- Guests: {self.details['adult_count']} adults and {self.details['child_count']} children\n"
            f"- Room: {self.details['room_type']}\n"
            f"- Estimated amount: INR {self.details['estimated_amount']:,.0f}\n"
            "- Status: Pending - not a confirmed reservation\n"
            "Reply “Yes” to save this enquiry, or “No” to change it."
        )
        self.awaiting_confirmation = True
        return summary
