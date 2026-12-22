import pytest

from config import load_hotel_profile
from services.availability_service import (
    calculate_booking_estimate,
    check_room_availability,
    validate_date_range,
)


@pytest.fixture
def profile():
    return load_hotel_profile()


def test_valid_date_range(profile):
    start, end = validate_date_range("2027-02-10", "2027-02-12")
    assert (end - start).days == 2


def test_invalid_date_range(profile):
    with pytest.raises(ValueError, match="later"):
        validate_date_range("2027-02-12", "2027-02-10")


def test_room_availability(profile):
    result = check_room_availability(
        "2027-03-10", "2027-03-12", 2, "Deluxe Garden", profile
    )
    assert result["available"] is True
    assert result["available_rooms"] == 4


def test_no_room_available_case(profile):
    result = check_room_availability(
        "2026-12-24", "2026-12-27", 2, "Deluxe Garden", profile
    )
    assert result["available"] is False
    assert result["reason"] == "no_inventory"


def test_room_capacity(profile):
    result = check_room_availability(
        "2027-03-10", "2027-03-12", 6, "Family Suite", profile
    )
    assert result["available"] is False
    assert result["reason"] == "capacity"


def test_guest_count_must_be_positive(profile):
    with pytest.raises(ValueError, match="at least 1"):
        check_room_availability(
            "2027-03-10", "2027-03-12", 0, "Deluxe Garden", profile
        )


def test_price_estimate(profile):
    estimate = calculate_booking_estimate(
        "Premium Pool", "2027-04-01", "2027-04-04", profile
    )
    assert estimate["night_count"] == 3
    assert estimate["nightly_rate"] == 9200
    assert estimate["estimated_amount"] == 27600
