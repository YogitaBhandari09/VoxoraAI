from datetime import date
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.models import Guest, Reservation, RoomCategory


def seed_inventory(db: Session) -> None:
    if db.scalar(select(RoomCategory).limit(1)):
        return
    categories = [
        ("Deluxe Garden", 2, 8, 6800, "Garden-view room with king bed."),
        ("Premium Pool", 3, 6, 9200, "Pool-view room with private balcony."),
        ("Family Suite", 4, 5, 12500, "Spacious suite for families."),
        ("Royal Villa", 6, 2, 22000, "Private villa with a plunge pool."),
    ]
    for name, capacity, inventory, price, description in categories:
        db.add(RoomCategory(name=name, capacity=capacity, inventory=inventory,
                           price_per_night=price, description=description))
    db.commit()


def check_availability(db: Session, check_in: date, check_out: date,
                       guests: int, category_name: str | None = None) -> list[dict]:
    if check_out <= check_in:
        raise ValueError("Check-out must be later than check-in.")
    if guests < 1:
        raise ValueError("Guest count must be at least 1.")
    query = select(RoomCategory)
    if category_name:
        query = query.where(RoomCategory.name == category_name)
    result = []
    for category in db.scalars(query).all():
        if guests > category.capacity:
            continue
        overlapping = db.scalars(
            select(Reservation).where(
                Reservation.room_category_id == category.id,
                Reservation.status == "confirmed",
                Reservation.check_in < check_out,
                Reservation.check_out > check_in,
            )
        ).all()
        available = max(0, category.inventory - len(overlapping))
        if available:
            result.append({
                "room_category": category.name,
                "available_rooms": available,
                "capacity": category.capacity,
                "nightly_rate": category.price_per_night,
                "night_count": (check_out - check_in).days,
                "estimated_total": category.price_per_night * (check_out - check_in).days,
            })
    return result


def create_reservation(db: Session, payload: dict) -> dict:
    category = db.scalar(select(RoomCategory).where(
        RoomCategory.name == payload["room_category"]))
    if not category:
        raise ValueError("Unknown room category.")
    availability = check_availability(
        db, payload["check_in"], payload["check_out"],
        payload["adult_count"] + payload.get("child_count", 0),
        payload["room_category"],
    )
    if not availability:
        raise ValueError("No room is available for the selected dates.")

    guest = Guest(
        name=payload["guest_name"].strip(),
        contact_number=payload["contact_number"].strip(),
        email=payload.get("email"),
    )
    db.add(guest)
    db.flush()
    reference = "RV-" + uuid4().hex[:8].upper()
    reservation = Reservation(
        booking_reference=reference,
        guest_id=guest.id,
        room_category_id=category.id,
        check_in=payload["check_in"],
        check_out=payload["check_out"],
        adult_count=payload["adult_count"],
        child_count=payload.get("child_count", 0),
        status="confirmed",
        estimated_amount=availability[0]["estimated_total"],
    )
    db.add(reservation)
    db.commit()
    db.refresh(reservation)
    return {
        "booking_reference": reservation.booking_reference,
        "status": "confirmed",
        "room_category": category.name,
        "check_in": str(reservation.check_in),
        "check_out": str(reservation.check_out),
        "guest_name": guest.name,
        "estimated_amount": reservation.estimated_amount,
        "simulated": True,
    }
