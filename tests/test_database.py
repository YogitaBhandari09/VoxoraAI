from pathlib import Path

import pytest

from database.db import (
    create_booking_enquiry,
    get_enquiries,
    initialize_database,
    update_enquiry_status,
)


@pytest.fixture
def temp_db(tmp_path: Path):
    return tmp_path / "test-enquiries.db"


def test_database_initialization(temp_db):
    initialize_database(temp_db)
    enquiries = get_enquiries(temp_db)
    assert enquiries == []


def test_save_enquiry(temp_db):
    details = {
        "guest_name": "Aarav Sharma",
        "contact_number": "9876543210",
        "email": "aarav@example.com",
        "check_in": "2027-05-10",
        "check_out": "2027-05-12",
        "adult_count": 2,
        "child_count": 1,
        "room_type": "Family Suite",
        "estimated_amount": 25000,
        "special_requests": "Quiet room",
    }
    enquiry_id = create_booking_enquiry(details, temp_db)
    assert enquiry_id == 1


def test_fetch_enquiries(temp_db):
    create_booking_enquiry(
        {
            "guest_name": "Meera",
            "contact_number": "9876501234",
            "check_in": "2027-05-10",
            "check_out": "2027-05-12",
            "adult_count": 2,
            "child_count": 0,
            "room_type": "Deluxe Garden",
        },
        temp_db,
    )
    rows = get_enquiries(temp_db)
    assert len(rows) == 1
    assert rows[0]["guest_name"] == "Meera"
    assert rows[0]["status"] == "Pending - not a confirmed reservation"


def test_missing_booking_fields(temp_db):
    with pytest.raises(ValueError, match="Missing enquiry fields"):
        create_booking_enquiry(
            {
                "guest_name": "Meera",
                "contact_number": "",
            },
            temp_db,
        )


def test_update_status(temp_db):
    enquiry_id = create_booking_enquiry(
        {
            "guest_name": "Meera",
            "contact_number": "9876501234",
            "check_in": "2027-05-10",
            "check_out": "2027-05-12",
            "adult_count": 1,
            "child_count": 0,
            "room_type": "Deluxe Garden",
        },
        temp_db,
    )
    assert update_enquiry_status(enquiry_id, "Followed up", temp_db)
    assert get_enquiries(temp_db)[0]["status"] == "Followed up"
