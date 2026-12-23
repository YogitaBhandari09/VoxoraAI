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
                       guests: int, category_name: str | None = None,
                       exclude_booking_reference: str | None = None) -> list[dict]:
    if check_in < date.today():
        raise ValueError("Check-in cannot be in the past.")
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
        overlapping_query = (
            select(Reservation).where(
                Reservation.room_category_id == category.id,
                Reservation.status == "confirmed",
                Reservation.check_in < check_out,
                Reservation.check_out > check_in,
            )
        )
        if exclude_booking_reference:
            overlapping_query = overlapping_query.where(
                Reservation.booking_reference != exclude_booking_reference.strip().upper()
            )
        overlapping = db.scalars(overlapping_query).all()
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


def get_reservation(db: Session, booking_reference: str, contact_number: str) -> dict:
    reservation = db.scalar(
        select(Reservation).join(Guest).where(
            Reservation.booking_reference == booking_reference.strip().upper(),
            Guest.contact_number == contact_number.strip(),
        )
    )
    if not reservation:
        raise LookupError("Reservation not found or contact details do not match.")
    category = db.get(RoomCategory, reservation.room_category_id)
    return {
        "booking_reference": reservation.booking_reference,
        "status": reservation.status,
        "room_category": category.name,
        "check_in": str(reservation.check_in),
        "check_out": str(reservation.check_out),
        "adult_count": reservation.adult_count,
        "child_count": reservation.child_count,
        "estimated_amount": reservation.estimated_amount,
        "simulated": True,
    }


def cancel_reservation(db: Session, booking_reference: str, contact_number: str, confirmed: bool = False) -> dict:
    if not confirmed:
        raise ValueError("Cancellation requires explicit confirmation.")
    reservation = db.scalar(
        select(Reservation).join(Guest).where(
            Reservation.booking_reference == booking_reference.strip().upper(),
            Guest.contact_number == contact_number.strip(),
        )
    )
    if not reservation:
        raise LookupError("Reservation not found or contact details do not match.")
    if reservation.status == "cancelled":
        return get_reservation(db, booking_reference, contact_number)
    reservation.status = "cancelled"
    db.commit()
    db.refresh(reservation)
    return get_reservation(db, booking_reference, contact_number)


def modify_reservation(db: Session, payload: dict) -> dict:
    if not payload.get("confirmed"):
        raise ValueError("Modification requires explicit confirmation.")
    reservation = db.scalar(
        select(Reservation).join(Guest).where(
            Reservation.booking_reference == payload["booking_reference"].strip().upper(),
            Guest.contact_number == payload["contact_number"].strip(),
        )
    )
    if not reservation:
        raise LookupError("Reservation not found or contact details do not match.")
    if reservation.status == "cancelled":
        raise ValueError("A cancelled reservation cannot be modified.")

    new_check_in = payload.get("check_in") or reservation.check_in
    new_check_out = payload.get("check_out") or reservation.check_out
    new_adults = payload.get("adult_count") or reservation.adult_count
    new_children = payload.get("child_count")
    if new_children is None:
        new_children = reservation.child_count
    category_name = payload.get("room_category")
    if category_name:
        category = db.scalar(select(RoomCategory).where(RoomCategory.name == category_name))
        if not category:
            raise ValueError("Unknown room category.")
        category_id = category.id
    else:
        category = db.get(RoomCategory, reservation.room_category_id)
        category_id = category.id

    availability = check_availability(
        db,
        new_check_in,
        new_check_out,
        new_adults + new_children,
        category.name,
        payload["booking_reference"],
    )
    reservation.check_in = new_check_in
    reservation.check_out = new_check_out
    reservation.adult_count = new_adults
    reservation.child_count = new_children
    reservation.room_category_id = category_id
    reservation.estimated_amount = availability[0]["estimated_total"]
    db.commit()
    db.refresh(reservation)
    return get_reservation(db, payload["booking_reference"], payload["contact_number"])
