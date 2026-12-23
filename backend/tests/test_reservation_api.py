from datetime import date

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database.db import Base
from backend.app.models.models import RoomCategory
from backend.app.services.reservation_service import create_reservation, seed_inventory


def test_simulated_reservation_creation_and_availability():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    seed_inventory(db)

    category = db.query(RoomCategory).filter_by(name="Deluxe Garden").one()
    result = create_reservation(db, {
        "guest_name": "Test Guest",
        "contact_number": "9876543210",
        "email": None,
        "room_category": category.name,
        "check_in": date(2027, 3, 10),
        "check_out": date(2027, 3, 12),
        "adult_count": 2,
        "child_count": 0,
    })

    assert result["booking_reference"].startswith("RV-")
    assert result["simulated"] is True
    assert result["estimated_amount"] == 13600
