from config import load_hotel_profile
from services.gemini_service import GeminiService
from services.receptionist import Receptionist


class MockGemini(GeminiService):
    def __init__(self):
        self.api_key = None
        self.client = None


def test_missing_booking_fields():
    receptionist = Receptionist(load_hotel_profile(), MockGemini())
    assert receptionist.missing_booking_fields() == [
        "guest_name",
        "contact_number",
        "check_in",
        "check_out",
        "adult_count",
        "room_type",
    ]


def test_greeting():
    receptionist = Receptionist(load_hotel_profile(), MockGemini())
    response = receptionist.process_text("Hello", [])
    assert "Welcome to The Palm Grove Resort" in response


def test_hindi_pool_faq():
    receptionist = Receptionist(load_hotel_profile(), MockGemini())
    response = receptionist.process_text("क्या यहां स्विमिंग pool है?", [])
    assert "swimming pool" in response


def test_booking_flow_asks_for_missing_fields():
    receptionist = Receptionist(load_hotel_profile(), MockGemini())
    response = receptionist.process_text("I want to book a room for my family", [])
    assert "name" in response.lower() or "check-in" in response.lower()


def test_confirmation_summary():
    receptionist = Receptionist(load_hotel_profile(), MockGemini())
    receptionist.details.update({
        "guest_name": "Meera",
        "contact_number": "9876501234",
        "check_in": "2027-05-10",
        "check_out": "2027-05-12",
        "adult_count": 2,
        "child_count": 1,
        "room_type": "Family Suite",
    })
    response = receptionist.summary_for_confirmation()
    assert "Pending - not a confirmed reservation" in response
    assert receptionist.awaiting_confirmation is True


def test_external_gemini_calls_mocked():
    receptionist = Receptionist(load_hotel_profile(), MockGemini())
    assert receptionist.gemini.is_configured() is False
