from datetime import date
from typing import Any


def parse_hotel_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip())


def validate_date_range(check_in: str | date, check_out: str | date) -> tuple[date, date]:
    start = parse_hotel_date(check_in)
    end = parse_hotel_date(check_out)
    if end <= start:
        raise ValueError("Check-out must be later than check-in.")
    return start, end


def check_room_availability(
    check_in: str,
    check_out: str,
    guests: int,
    room_type: str,
    profile: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(guests, int) or isinstance(guests, bool) or guests < 1:
        raise ValueError("Guest count must be at least 1.")

    start, end = validate_date_range(check_in, check_out)
    rooms = profile["room_categories"]
    if room_type not in rooms:
        raise ValueError("Unknown room type.")

    room = rooms[room_type]
    if guests > room["capacity"]:
        return {
            "available": False,
            "reason": "capacity",
            "message": f"The {room_type} supports up to {room['capacity']} guests.",
            "available_rooms": 0,
            "room_type": room_type,
            "night_count": (end - start).days,
        }

    unavailable = 0
    for reservation in profile.get("sample_reservations", []):
        if reservation["room_type"] != room_type:
            continue
        reserved_start = parse_hotel_date(reservation["check_in"])
        reserved_end = parse_hotel_date(reservation["check_out"])
        if start < reserved_end and end > reserved_start:
            unavailable += int(reservation["rooms"])

    available_rooms = max(0, int(room["inventory"]) - unavailable)
    available = available_rooms > 0
    return {
        "available": available,
        "reason": None if available else "no_inventory",
        "message": (
            f"{room_type} is available for these dates."
            if available
            else f"Sorry, no {room_type} rooms are available for these dates."
        ),
        "available_rooms": available_rooms,
        "room_type": room_type,
        "night_count": (end - start).days,
    }


def calculate_booking_estimate(
    room_type: str,
    check_in: str,
    check_out: str,
    profile: dict[str, Any],
) -> dict[str, Any]:
    start, end = validate_date_range(check_in, check_out)
    rooms = profile["room_categories"]
    if room_type not in rooms:
        raise ValueError("Unknown room type.")
    nights = (end - start).days
    nightly_rate = int(rooms[room_type]["price_per_night"])
    total = nightly_rate * nights
    return {
        "room_type": room_type,
        "night_count": nights,
        "nightly_rate": nightly_rate,
        "estimated_amount": total,
    }
