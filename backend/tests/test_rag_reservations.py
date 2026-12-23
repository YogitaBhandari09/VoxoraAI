from datetime import date
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database.db import Base
from backend.app.services.rag_service import HotelKnowledgeIndex
from backend.app.services.reservation_service import (
    check_availability,
    create_reservation,
    seed_inventory,
)


def test_rag_source_metadata_with_explicit_lexical_fallback(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "hotel_policies.md").write_text(
        "# Hotel Policies\n\nPets are not allowed in guest rooms.",
        encoding="utf-8",
    )
    index = HotelKnowledgeIndex(knowledge, tmp_path / "chroma")
    index.rebuild()

    results = index.retrieve("Can I bring a dog?", limit=2)

    assert results
    assert results[0]["source"] == "hotel_policies.md"
    assert index.semantic_retrieval_enabled is False


def test_mock_embedding_provider_returns_semantic_results(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "amenities.json").write_text(
        '{"pool": "The outdoor pool is open from 7 AM to 8 PM."}',
        encoding="utf-8",
    )

    def embedding_fn(texts):
        return [[1.0, 0.0] for _ in texts]

    index = HotelKnowledgeIndex(knowledge, tmp_path / "chroma", embedding_fn)
    assert index.rebuild() == 1
    assert index.semantic_retrieval_enabled is True
    results = index.retrieve("Is there somewhere to swim?")
    assert results
    assert results[0]["source"] == "amenities.json"


def test_availability_rejects_past_dates_and_successful_reservation():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    seed_inventory(db)

    try:
        check_availability(db, date(2020, 1, 1), date(2020, 1, 2), 2, "Deluxe Garden")
        assert False, "Past dates should be rejected"
    except ValueError as error:
        assert "past" in str(error)

    future = date.today().replace(year=date.today().year + 1)
    result = create_reservation(db, {
        "guest_name": "Test Guest",
        "contact_number": "9876543210",
        "email": None,
        "room_category": "Deluxe Garden",
        "check_in": future,
        "check_out": future.replace(day=min(future.day + 2, 28)),
        "adult_count": 2,
        "child_count": 0,
    })
    assert result["booking_reference"].startswith("RV-")
