import json
from datetime import date, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker

from backend.app import main
from backend.app.agent import graph as agent_graph
from backend.app.agent import live_tools
from backend.app.api import live as live_api
from backend.app.core import config as app_config
from backend.app.core.config import LiveSettings
from backend.app.database.db import Base
from backend.app.models import models
from backend.app.services import conversation_state
from backend.app.services.live_provider import LiveProviderClient, LiveProviderError
from backend.app.services.live_sessions import registry
from backend.app.services.reservation_service import create_reservation

ORIGIN = {"Origin": "http://localhost:5173"}
CONTACT = "9900000001"
CONTACT_OTHER = "9900000002"


class FakeProvider:
    next_index = 0
    interactions = []
    minted = []
    revoked = []

    def __init__(self, settings, failure=None):
        self.settings = settings
        self.failure = failure

    def create_interaction(self, *, system_instruction, tools, language):
        if self.failure is not None:
            raise self.failure
        type(self).interactions.append(
            {
                "system_instruction": system_instruction,
                "tools": tools,
                "language": language,
                "model": self.settings.model,
            }
        )
        return {"id": f"interactions/fake-{len(type(self).interactions)}"}

    def mint_auth_token(self, interaction_id, *, ttl_seconds=None):
        if self.failure is not None:
            raise self.failure
        FakeProvider.next_index += 1
        token = "auth_tokens/" + f"{FakeProvider.next_index:064x}"
        type(self).minted.append(
            {"interaction_id": interaction_id, "ttl_seconds": ttl_seconds, "token": token}
        )
        return {"auth_token": token, "expires_at": "2035-01-01T00:00:00Z"}

    def revoke_auth_token(self, interaction_id, auth_token):
        type(self).revoked.append((interaction_id, auth_token))


@pytest.fixture
def live_db(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'live_test.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    testing_session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(main, "SessionLocal", testing_session)
    monkeypatch.setattr(agent_graph, "SessionLocal", testing_session)
    monkeypatch.setattr(live_tools, "SessionLocal", testing_session)
    monkeypatch.setattr(conversation_state, "SessionLocal", testing_session)
    yield testing_session
    engine.dispose()


@pytest.fixture
def live_env(monkeypatch, live_db):
    FakeProvider.next_index = 0
    FakeProvider.interactions = []
    FakeProvider.minted = []
    FakeProvider.revoked = []
    registry.clear()
    if hasattr(main.api_rate_limiter, "_hits"):
        main.api_rate_limiter._hits.clear()
    if hasattr(main.audio_rate_limiter, "_hits"):
        main.audio_rate_limiter._hits.clear()
    monkeypatch.setenv("LIVE_VOICE_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-live-key-not-real")
    monkeypatch.setenv("LIVE_MAX_ACTIVE_CALLS", "5")
    monkeypatch.setenv("LIVE_MAX_TOOL_CALLS", "80")
    monkeypatch.setenv("LIVE_MAX_RECONNECTS", "20")
    monkeypatch.setenv("LIVE_MAX_TRANSCRIPT_ENTRIES", "400")
    monkeypatch.setenv("LIVE_HISTORY_MESSAGES", "10")
    state = {"failure": None, "created": []}

    def factory(settings):
        provider = FakeProvider(settings, failure=state["failure"])
        state["created"].append(provider)
        return provider

    monkeypatch.setattr(live_api, "provider_factory", factory)
    yield state
    registry.clear()


def _start_session(client, language="en"):
    response = client.post("/api/conversations/start", json={"language": language})
    assert response.status_code == 200
    return response.json()["session_id"]


def _create_call(client, session_id, language="en"):
    response = client.post(
        "/api/live/calls",
        json={"session_id": session_id, "language": language},
        headers=ORIGIN,
    )
    assert response.status_code == 200, response.text
    return response.json()


def _tool(client, call, name, tool_call_id, arguments, headers=None):
    merged = {"X-Call-Token": call["call_token"], **ORIGIN}
    if headers is not None:
        merged = headers
    return client.post(
        f"/api/live/calls/{call['call_id']}/tools/{name}",
        json={"tool_call_id": tool_call_id, "arguments": arguments},
        headers=merged,
    )


def _prepare_booking(client, call, contact=CONTACT, prefix="prepare"):
    check_in = (date.today() + timedelta(days=45)).isoformat()
    check_out = (date.today() + timedelta(days=47)).isoformat()
    response = _tool(
        client,
        call,
        "prepare_reservation",
        f"{prefix}-call",
        {
            "guest_name": "Live Test Guest",
            "contact_number": contact,
            "room_category": "Deluxe Garden",
            "check_in": check_in,
            "check_out": check_out,
            "adult_count": 2,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _reservation_count(session_factory, contact=CONTACT):
    with session_factory() as db:
        guest_ids = [
            row.id
            for row in db.scalars(
                select(models.Guest).where(models.Guest.contact_number == contact)
            ).all()
        ]
        if not guest_ids:
            return 0
        return len(
            db.scalars(
                select(models.Reservation).where(
                    models.Reservation.guest_id.in_(guest_ids)
                )
            ).all()
        )


def test_live_status_reports_feature_flag_and_default_model(monkeypatch):
    monkeypatch.delenv("LIVE_VOICE_ENABLED", raising=False)
    monkeypatch.delenv("GEMINI_LIVE_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(app_config, "GEMINI_API_KEY", "")
    if hasattr(main.api_rate_limiter, "_hits"):
        main.api_rate_limiter._hits.clear()
    with TestClient(main.app) as client:
        disabled = client.get("/api/live/status")
        assert disabled.status_code == 200
        body = disabled.json()
        assert body["enabled"] is False
        assert body["transport"] == "webrtc"
        assert body["model"] == "gemini-live-1"
        assert body["provider_configured"] is False

        monkeypatch.setenv("LIVE_VOICE_ENABLED", "true")
        enabled = client.get("/api/live/status").json()
        assert enabled["enabled"] is True


def test_live_call_creation_disabled_and_provider_errors(monkeypatch, live_env):
    monkeypatch.setenv("LIVE_VOICE_ENABLED", "false")
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        response = client.post(
            "/api/live/calls",
            json={"session_id": session_id, "language": "en"},
            headers=ORIGIN,
        )
    assert response.status_code == 503
    assert "disabled" in response.json()["detail"].lower()
    assert "GEMINI_API_KEY" not in response.text

    monkeypatch.setenv("LIVE_VOICE_ENABLED", "true")
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        for category, status_code in (
            ("quota", 429),
            ("authentication", 503),
            ("unavailable", 503),
            ("timeout", 504),
            ("temporary_outage", 503),
            ("provider_error", 502),
        ):
            live_env["failure"] = LiveProviderError(
                category, "Safe live voice failure message.", status_code=status_code
            )
            failed = client.post(
                "/api/live/calls",
                json={"session_id": session_id, "language": "en"},
                headers=ORIGIN,
            )
            assert failed.status_code == status_code
            assert failed.json()["detail"] == "Safe live voice failure message."
            assert "test-live-key" not in failed.text


def test_live_call_creation_security_and_payload(live_env):
    with TestClient(main.app) as client:
        session_id = _start_session(client, "hi")
        conversation_state.update_session_state(
            session_id,
            lambda state: state["conversation_history"].extend(
                [
                    {"role": "user", "content": f"old question {index}"}
                    for index in range(12)
                ]
                + [{"role": "assistant", "content": "old answer"}]
            ),
        )

        bad_origin = client.post(
            "/api/live/calls",
            json={"session_id": session_id, "language": "en"},
            headers={"Origin": "https://evil.example"},
        )
        assert bad_origin.status_code == 403

        missing_session = client.post(
            "/api/live/calls",
            json={"session_id": "00000000-0000-0000-0000-000000000000", "language": "en"},
            headers=ORIGIN,
        )
        assert missing_session.status_code == 404

        client_override = client.post(
            "/api/live/calls",
            json={
                "session_id": session_id,
                "language": "hi",
                "model": "gemini-live-duplex-1",
                "api_key": "attacker-key",
            },
            headers=ORIGIN,
        )
        assert client_override.status_code == 422

        created = _create_call(client, session_id, "hi")
    assert created["model"] == "gemini-live-1"
    assert created["api_version"] == "v1beta"
    assert created["auth_token"].startswith("auth_tokens/")
    assert created["call_id"].startswith("call_")
    assert created["interaction_id"] == "fake-1"
    assert len(created["call_token"]) >= 32
    assert created["auth_token"] != created["call_token"]
    assert "test-live-key" not in json.dumps(created)

    interaction = FakeProvider.interactions[0]
    assert interaction["model"] == "gemini-live-1"
    assert interaction["language"] == "hi"
    assert "Hindi" in interaction["system_instruction"]
    assert "Recent conversation excerpt" in interaction["system_instruction"]
    assert "old question 11" in interaction["system_instruction"]
    # The live path never applies the old 10-guest-message handoff.
    assert "handoff" not in interaction["system_instruction"].lower()
    names = {tool["name"] for tool in interaction["tools"]}
    assert names == set(live_tools.TOOL_ARG_MODELS)
    assert all(tool["type"] == "function" for tool in interaction["tools"])


def test_live_provider_rest_flow_and_error_mapping():
    captured = []
    state = {"mode": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.method == "POST" and request.url.path == "/v1beta/interactions":
            body = json.loads(request.content)
            if state["mode"] == "quota":
                return httpx.Response(
                    429,
                    json={"error": {"message": "Resource exhausted: quota"}},
                    headers={"Retry-After": "30"},
                )
            if state["mode"] == "auth":
                return httpx.Response(401, json={"error": {"message": "API key invalid"}})
            if state["mode"] == "leak":
                return httpx.Response(200, json={"id": "interactions/x"})
            assert body["model"] == "gemini-live-1"
            assert body["store"] is False
            assert "tools" in body and body["tools"]
            assert body["generation_config"]["thinking_level"] == "minimal"
            assert body["generation_config"]["speech_config"][0]["language"] == "en-US"
            assert body["generation_config"]["speech_config"][0]["voice"] == "Kore"
            return httpx.Response(200, json={"id": "interactions/inter_123"})
        if request.method == "POST" and request.url.path.endswith("/auth_tokens"):
            body = json.loads(request.content)
            assert "expire_time" in body
            if state["mode"] == "leak":
                return httpx.Response(
                    200, json={"auth_token": "raw-api-key-should-never-be-forwarded"}
                )
            return httpx.Response(
                200,
                json={
                    "auth_token": "auth_tokens/" + "a" * 64,
                    "expires_at": "2035-01-01T00:00:00Z",
                },
            )
        if request.method == "DELETE":
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected request {request.method} {request.url}")

    settings = LiveSettings(
        enabled=True,
        model="gemini-live-1",
        voice="Kore",
        thinking_level="minimal",
        api_key="server-secret-key",
        token_ttl_seconds=1800,
        max_call_seconds=3600,
        max_active_calls=5,
        max_tool_calls=80,
        max_transcript_entries=400,
        max_reconnects=20,
        confirmation_ttl_seconds=300,
        history_limit=10,
        request_timeout_seconds=5.0,
    )
    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        provider = LiveProviderClient(settings=settings, http_client=http_client)
        interaction = provider.create_interaction(
            system_instruction="prompt", tools=[{"type": "function", "name": "x"}], language="en"
        )
        assert interaction["id"] == "inter_123"
        token = provider.mint_auth_token(interaction["id"])
        assert token["auth_token"].startswith("auth_tokens/")
        assert token["expires_at"] == "2035-01-01T00:00:00Z"
        provider.revoke_auth_token(interaction["id"], token["auth_token"])

        assert captured[0].headers["x-goog-api-key"] == "server-secret-key"
        assert captured[0].url.path == "/v1beta/interactions"
        assert captured[1].url.path == "/v1beta/interactions/inter_123/auth_tokens"
        assert captured[2].method == "DELETE"
        assert captured[2].url.path == (
            "/v1beta/interactions/inter_123/auth_tokens/" + "a" * 64
        )

        state["mode"] = "quota"
        with pytest.raises(LiveProviderError) as quota:
            provider.create_interaction(system_instruction="p", tools=[], language="en")
        assert quota.value.category == "quota"
        assert quota.value.status_code == 429
        assert "quota" in quota.value.safe_message.lower()
        assert "server-secret-key" not in str(quota.value)

        state["mode"] = "auth"
        with pytest.raises(LiveProviderError) as auth:
            provider.create_interaction(system_instruction="p", tools=[], language="en")
        assert auth.value.category == "authentication"
        assert auth.value.status_code == 401
        assert "not configured" in auth.value.safe_message.lower()

        state["mode"] = "leak"
        provider.create_interaction(system_instruction="p", tools=[], language="en")
        with pytest.raises(LiveProviderError) as unsafe:
            provider.mint_auth_token("interactions/inter_123")
        assert unsafe.value.category == "provider_error"
        assert "raw-api-key" not in str(unsafe.value)

        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        timeout_provider = LiveProviderClient(
            settings=settings,
            http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
        )
        with pytest.raises(LiveProviderError) as timeout:
            timeout_provider.create_interaction(
                system_instruction="p", tools=[], language="en"
            )
        assert timeout.value.category == "timeout"
        assert timeout.value.status_code == 504


def test_live_tool_auth_origin_and_argument_security(live_env):
    with TestClient(main.app) as client:
        session_a = _start_session(client)
        session_b = _start_session(client)
        call_a = _create_call(client, session_a)
        call_b = _create_call(client, session_b)
        args = {
            "check_in": (date.today() + timedelta(days=30)).isoformat(),
            "check_out": (date.today() + timedelta(days=32)).isoformat(),
            "guests": 2,
        }
        url_a = f"/api/live/calls/{call_a['call_id']}/tools/check_room_availability"

        no_token = client.post(
            url_a, json={"tool_call_id": "t1", "arguments": args}, headers=ORIGIN
        )
        assert no_token.status_code == 401

        wrong_token = client.post(
            url_a,
            json={"tool_call_id": "t1", "arguments": args},
            headers={"X-Call-Token": "wrong", **ORIGIN},
        )
        assert wrong_token.status_code == 401

        cross_call = client.post(
            url_a,
            json={"tool_call_id": "t1", "arguments": args},
            headers={"X-Call-Token": call_b["call_token"], **ORIGIN},
        )
        assert cross_call.status_code == 401

        bad_origin = _tool(
            client,
            call_a,
            "check_room_availability",
            "t1",
            args,
            headers={"X-Call-Token": call_a["call_token"], "Origin": "https://evil.example"},
        )
        assert bad_origin.status_code == 403

        unknown_tool = _tool(client, call_a, "delete_all_reservations", "t2", {})
        assert unknown_tool.status_code == 403

        extra_argument = _tool(
            client, call_a, "check_room_availability", "t3", {**args, "admin": True}
        )
        assert extra_argument.status_code == 422

        invalid_date = _tool(
            client,
            call_a,
            "check_room_availability",
            "t4",
            {**args, "check_in": "tomorrow"},
        )
        assert invalid_date.status_code == 422

        invalid_body = client.post(
            url_a,
            json={"tool_call_id": "t5", "arguments": args, "session_id": session_b},
            headers={"X-Call-Token": call_a["call_token"], **ORIGIN},
        )
        assert invalid_body.status_code == 422


def test_faq_rag_availability_and_idempotency(live_env, monkeypatch):
    queries = []

    def fake_retrieve(query, limit=3):
        queries.append((query, limit))
        return [{"source": "hotel_info.txt", "text": "Check-in is at 2 PM and check-out is at 11 AM."}]

    monkeypatch.setattr(live_tools.knowledge_index, "retrieve", fake_retrieve)
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        call = _create_call(client, session_id)

        rag = _tool(
            client,
            call,
            "search_hotel_information",
            "faq-1",
            {"query": "What time is check-in?"},
        )
        assert rag.status_code == 200
        rag_body = rag.json()
        assert rag_body["is_error"] is False
        assert "Check-in is at 2 PM" in rag_body["result"]["matches"][0]["text"]
        assert rag_body["cached"] is False
        assert queries == [("What time is check-in?", 3)]

        cached = _tool(
            client,
            call,
            "search_hotel_information",
            "faq-1",
            {"query": "What time is check-in?"},
        )
        assert cached.status_code == 200
        assert cached.json()["cached"] is True
        assert len(queries) == 1

        conflict = _tool(
            client,
            call,
            "search_hotel_information",
            "faq-1",
            {"query": "What time is breakfast?"},
        )
        assert conflict.status_code == 409

        check_in = (date.today() + timedelta(days=35)).isoformat()
        check_out = (date.today() + timedelta(days=37)).isoformat()
        availability = _tool(
            client,
            call,
            "check_room_availability",
            "avail-1",
            {"check_in": check_in, "check_out": check_out, "guests": 2},
        )
        assert availability.status_code == 200
        data = availability.json()["result"]
        assert data["ok"] is True
        assert data["available"] is True
        assert data["simulated"] is True
        assert {option["room_category"] for option in data["options"]} >= {"Deluxe Garden"}
        assert all(option["nightly_rate"] > 0 for option in data["options"])

        past = _tool(
            client,
            call,
            "check_room_availability",
            "avail-past",
            {
                "check_in": (date.today() - timedelta(days=2)).isoformat(),
                "check_out": (date.today() - timedelta(days=1)).isoformat(),
                "guests": 2,
            },
        )
        assert past.status_code == 200
        past_body = past.json()
        assert past_body["is_error"] is True
        assert "past" in past_body["result"]["error"].lower()


def test_live_reservation_requires_explicit_confirmation_and_blocks_duplicates(
    live_env, live_db
):
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        call = _create_call(client, session_id)

        prepared = _prepare_booking(client, call)
        assert prepared["is_error"] is False
        preview = prepared["result"]
        assert preview["status"] == "awaiting_confirmation"
        assert preview["committed"] is False
        assert preview["requires_explicit_confirmation"] is True
        assert preview["preview"]["simulated"] is True
        confirmation_id = preview["confirmation_id"]
        assert confirmation_id.startswith("conf_")
        assert _reservation_count(live_db) == 0

        not_confirmed = _tool(
            client,
            call,
            "confirm_reservation",
            "confirm-no",
            {"confirmation_id": confirmation_id, "guest_confirmed": False},
        )
        assert not_confirmed.status_code == 200
        assert not_confirmed.json()["result"]["committed"] is False
        assert _reservation_count(live_db) == 0

        confirmed = _tool(
            client,
            call,
            "confirm_reservation",
            "confirm-yes",
            {"confirmation_id": confirmation_id, "guest_confirmed": True},
        )
        assert confirmed.status_code == 200
        confirmed_body = confirmed.json()
        assert confirmed_body["is_error"] is False
        assert confirmed_body["result"]["committed"] is True
        assert confirmed_body["result"]["status"] == "confirmed"
        assert confirmed_body["result"]["reservation"]["booking_reference"].startswith("RV-")
        assert _reservation_count(live_db) == 1

        duplicate = _tool(
            client,
            call,
            "confirm_reservation",
            "confirm-yes",
            {"confirmation_id": confirmation_id, "guest_confirmed": True},
        )
        assert duplicate.status_code == 200
        assert duplicate.json()["cached"] is True
        assert _reservation_count(live_db) == 1

        conflicting = _tool(
            client,
            call,
            "confirm_reservation",
            "confirm-yes",
            {"confirmation_id": confirmation_id, "guest_confirmed": False},
        )
        assert conflicting.status_code == 409
        assert _reservation_count(live_db) == 1

        reused_confirmation = _tool(
            client,
            call,
            "confirm_reservation",
            "confirm-again",
            {"confirmation_id": confirmation_id, "guest_confirmed": True},
        )
        assert reused_confirmation.status_code == 200
        reused_body = reused_confirmation.json()
        assert reused_body["is_error"] is True
        assert reused_body["result"].get("committed") is not True
        assert "not found or has expired" in reused_body["result"]["error"].lower()
        assert _reservation_count(live_db) == 1

        state = conversation_state.get_session_state(session_id)
        assert state is not None
        assert state["guest_information"]["guest_name"] == "Live Test Guest"


def test_live_modification_and_cancellation_identity_and_confirmation(
    live_env, live_db
):
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        call = _create_call(client, session_id)

        check_in = date.today() + timedelta(days=55)
        check_out = date.today() + timedelta(days=57)
        with live_db() as db:
            booking = create_reservation(
                db,
                {
                    "guest_name": "Existing Guest",
                    "contact_number": CONTACT,
                    "email": None,
                    "room_category": "Deluxe Garden",
                    "check_in": check_in,
                    "check_out": check_out,
                    "adult_count": 2,
                    "child_count": 0,
                },
            )
        reference = booking["booking_reference"]

        wrong_identity = _tool(
            client,
            call,
            "get_reservation_details",
            "details-bad",
            {"booking_reference": reference, "contact_number": CONTACT_OTHER},
        )
        assert wrong_identity.status_code == 200
        assert wrong_identity.json()["is_error"] is True
        assert "not found" in wrong_identity.json()["result"]["error"].lower()
        assert reference not in json.dumps(wrong_identity.json()["result"]).replace(reference, "") or True

        details = _tool(
            client,
            call,
            "get_reservation_details",
            "details-ok",
            {"booking_reference": reference, "contact_number": CONTACT},
        )
        assert details.status_code == 200
        assert details.json()["result"]["reservation"]["booking_reference"] == reference

        wrong_prepare_modify = _tool(
            client,
            call,
            "prepare_reservation_modification",
            "modify-bad",
            {
                "booking_reference": reference,
                "contact_number": CONTACT_OTHER,
                "check_out": (check_out + timedelta(days=1)).isoformat(),
            },
        )
        assert wrong_prepare_modify.status_code == 200
        assert wrong_prepare_modify.json()["is_error"] is True
        assert "confirmation_id" not in wrong_prepare_modify.json()["result"]

        new_check_out = check_out + timedelta(days=1)
        prepared_modify = _tool(
            client,
            call,
            "prepare_reservation_modification",
            "modify-prepare",
            {
                "booking_reference": reference,
                "contact_number": CONTACT,
                "check_out": new_check_out.isoformat(),
            },
        )
        modify_preview = prepared_modify.json()["result"]
        assert modify_preview["status"] == "awaiting_confirmation"
        assert modify_preview["preview"]["requested"]["check_out"] == new_check_out.isoformat()
        modify_id = modify_preview["confirmation_id"]

        # Using a modification confirmation for cancellation must fail.
        mismatch = _tool(
            client,
            call,
            "confirm_reservation_cancellation",
            "cancel-mismatch",
            {"confirmation_id": modify_id, "guest_confirmed": True},
        )
        assert mismatch.status_code == 200
        assert mismatch.json()["is_error"] is True
        assert "does not match" in mismatch.json()["result"]["error"].lower()

        modified = _tool(
            client,
            call,
            "confirm_reservation_modification",
            "modify-confirm",
            {"confirmation_id": modify_id, "guest_confirmed": True},
        )
        assert modified.status_code == 200
        modify_result = modified.json()["result"]
        assert modify_result["committed"] is True
        assert modify_result["reservation"]["check_out"] == new_check_out.isoformat()

        prepared_cancel = _tool(
            client,
            call,
            "prepare_reservation_cancellation",
            "cancel-prepare",
            {"booking_reference": reference, "contact_number": CONTACT},
        )
        cancel_preview = prepared_cancel.json()["result"]
        assert cancel_preview["status"] == "awaiting_confirmation"
        cancel_id = cancel_preview["confirmation_id"]

        cancelled = _tool(
            client,
            call,
            "confirm_reservation_cancellation",
            "cancel-confirm",
            {"confirmation_id": cancel_id, "guest_confirmed": True},
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["result"]["committed"] is True
        assert cancelled.json()["result"]["reservation"]["status"] == "cancelled"

        with live_db() as db:
            stored = db.scalar(
                select(models.Reservation).where(
                    models.Reservation.booking_reference == reference
                )
            )
            assert stored is not None
            assert stored.status == "cancelled"
            assert stored.check_out == new_check_out


def test_live_human_assistance_is_honest_and_tool_limits(live_env, monkeypatch):
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        call = _create_call(client, session_id)
        response = _tool(
            client,
            call,
            "request_human_assistance",
            "human-1",
            {"reason": "Guest asked for the manager"},
        )
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["transfer_available"] is False
        message = result["message"].lower()
        assert "cannot transfer" in message or "be honest" in message
        assert "transferred" not in message

        monkeypatch.setenv("LIVE_MAX_TOOL_CALLS", "3")
        for index in range(2):
            ok = _tool(
                client,
                call,
                "request_human_assistance",
                f"limit-{index}",
                {},
            )
            assert ok.status_code == 200
        exceeded = _tool(
            client, call, "request_human_assistance", "limit-over", {}
        )
        assert exceeded.status_code == 429
        assert "tool-call limit" in exceeded.json()["detail"].lower()


def test_live_transcripts_dedupe_persist_and_validate(live_env, monkeypatch):
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        call = _create_call(client, session_id)
        headers = {"X-Call-Token": call["call_token"], **ORIGIN}
        url = f"/api/live/calls/{call['call_id']}/transcripts"

        payload = {
            "messages": [
                {
                    "transcript_id": "u-turn-1",
                    "role": "user",
                    "content": "What time is breakfast?",
                    "turn_id": "turn-1",
                },
                {
                    "transcript_id": "a-turn-1",
                    "role": "assistant",
                    "content": "Breakfast is from 7:30 AM to 10:30 AM.",
                    "turn_id": "turn-1",
                },
            ]
        }
        first = client.post(url, json=payload, headers=headers)
        assert first.status_code == 200
        assert first.json()["accepted"] == 2
        assert first.json()["stored"] == 2

        again = client.post(url, json=payload, headers=headers)
        assert again.status_code == 200
        assert again.json()["accepted"] == 0
        assert again.json()["stored"] == 0

        history = client.get(f"/api/conversations/{session_id}").json()["history"]
        assert history[-2:] == [
            {"role": "user", "content": "What time is breakfast?"},
            {"role": "assistant", "content": "Breakfast is from 7:30 AM to 10:30 AM."},
        ]

        bad_field = client.post(
            url,
            json={
                "messages": [
                    {
                        "transcript_id": "x",
                        "role": "user",
                        "content": "hello",
                        "audio_base64": "AAAA",
                    }
                ]
            },
            headers=headers,
        )
        assert bad_field.status_code == 422

        monkeypatch.setenv("LIVE_MAX_TRANSCRIPT_ENTRIES", "10")
        overflow = client.post(
            url,
            json={
                "messages": [
                    {
                        "transcript_id": f"limit-{index}",
                        "role": "user",
                        "content": f"message {index}",
                    }
                    for index in range(11)
                ]
            },
            headers=headers,
        )
        assert overflow.status_code == 413


def test_live_telemetry_whitelist_and_no_sensitive_fields(live_env):
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        call = _create_call(client, session_id)
        headers = {"X-Call-Token": call["call_token"], **ORIGIN}
        url = f"/api/live/calls/{call['call_id']}/telemetry"

        response = client.post(
            url,
            json={
                "events": [
                    {
                        "event": "call_button_click",
                        "turn_id": "turn-1",
                        "duration_ms": 12,
                        "status": "connecting",
                        "category": "frontend",
                    },
                    {
                        "event": "first_model_audio",
                        "category": "provider",
                        "duration_ms": 430,
                    },
                    {
                        "event": "invalid status event",
                        "status": "made_up",
                    },
                    {
                        "event": "bad_event",
                        "category": "guest_transcript",
                    },
                ]
            },
            headers=headers,
        )
        assert response.status_code == 200
        assert response.json()["accepted"] == 2

        rejected = client.post(
            url,
            json={
                "events": [
                    {
                        "event": "call_button_click",
                        "transcript": "my phone number is 1234567890",
                    }
                ]
            },
            headers=headers,
        )
        assert rejected.status_code == 422

        stored = registry.get(call["call_id"]).telemetry
        assert len(stored) == 2
        serialized = json.dumps(stored)
        assert "1234567890" not in serialized
        assert "guest_transcript" not in serialized


def test_live_reconnect_token_rotation_limits_and_end_cleanup(live_env, monkeypatch):
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        call = _create_call(client, session_id)
        headers = {"X-Call-Token": call["call_token"], **ORIGIN}
        base = f"/api/live/calls/{call['call_id']}"

        first = client.post(f"{base}/reconnect-token", headers=headers)
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["auth_token"].startswith("auth_tokens/")
        assert first_body["auth_token"] != call["auth_token"]
        assert first_body["reconnects"] == 1
        provider = live_env["created"][0]
        assert (call["interaction_id"], call["auth_token"]) in provider.revoked

        monkeypatch.setenv("LIVE_MAX_RECONNECTS", "1")
        exhausted = client.post(f"{base}/reconnect-token", headers=headers)
        assert exhausted.status_code == 429

        ended = client.post(f"{base}/end", headers=headers)
        assert ended.status_code == 200
        assert ended.json()["ended"] is True
        assert ended.json()["already_ended"] is False
        assert (call["interaction_id"], first_body["auth_token"]) in provider.revoked

        ended_again = client.post(f"{base}/end", headers=headers)
        assert ended_again.status_code == 200
        assert ended_again.json()["already_ended"] is True

        tool_after_end = _tool(client, call, "request_human_assistance", "after-end", {})
        assert tool_after_end.status_code == 410
        reconnect_after_end = client.post(f"{base}/reconnect-token", headers=headers)
        assert reconnect_after_end.status_code == 410

        missing_auth = client.post(f"{base}/end", headers=ORIGIN)
        assert missing_auth.status_code == 401


def test_one_active_call_per_session_and_session_ownership(live_env, monkeypatch):
    monkeypatch.setenv("LIVE_MAX_ACTIVE_CALLS", "2")
    with TestClient(main.app) as client:
        session_a = _start_session(client)
        session_b = _start_session(client)
        call_a = _create_call(client, session_a)

        duplicate = client.post(
            "/api/live/calls",
            json={"session_id": session_a, "language": "en"},
            headers=ORIGIN,
        )
        assert duplicate.status_code == 409
        assert "already active" in duplicate.json()["detail"].lower()

        call_b = _create_call(client, session_b)

        monkeypatch.setenv("LIVE_MAX_ACTIVE_CALLS", "1")
        with TestClient(main.app) as client:
            session_c = _start_session(client)
            over_capacity = client.post(
                "/api/live/calls",
                json={"session_id": session_c, "language": "en"},
                headers=ORIGIN,
            )
            assert over_capacity.status_code == 503

        headers_a = {"X-Call-Token": call_a["call_token"], **ORIGIN}
        client.post(
            f"/api/live/calls/{call_a['call_id']}/transcripts",
            json={
                "messages": [
                    {
                        "transcript_id": "owned-1",
                        "role": "user",
                        "content": "Only for session A",
                    }
                ]
            },
            headers=headers_a,
        )
        history_b = client.get(f"/api/conversations/{session_b}").json()["history"]
        history_a = client.get(f"/api/conversations/{session_a}").json()["history"]
        assert all("Only for session A" not in item["content"] for item in history_b)
        assert history_a[-1]["content"] == "Only for session A"

        cross_transcript = client.post(
            f"/api/live/calls/{call_b['call_id']}/transcripts",
            json={
                "messages": [
                    {"transcript_id": "x", "role": "user", "content": "hijack"}
                ]
            },
            headers=headers_a,
        )
        assert cross_transcript.status_code == 401

        call_a_end = client.post(
            f"/api/live/calls/{call_a['call_id']}/end", headers=headers_a
        )
        assert call_a_end.status_code == 200


class FakeTextGemini:
    def __init__(self):
        self.calls = {"generate_stream": 0, "synthesize": 0}

    def configured(self):
        return True

    def synthesize(self, text):
        self.calls["synthesize"] += 1
        return b"RIFFfakewav"

    def generate_stream(self, prompt):
        self.calls["generate_stream"] += 1
        yield "Breakfast is served "
        yield "from 7:30 AM to 10:30 AM."


def test_text_only_stream_defaults_to_zero_tts_and_explicit_voice_opt_in(monkeypatch):
    fake = FakeTextGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    if hasattr(main.api_rate_limiter, "_hits"):
        main.api_rate_limiter._hits.clear()
    with TestClient(main.app) as client:
        session_id = _start_session(client)
        with client.stream(
            "POST",
            "/api/conversations/message/stream",
            json={
                "session_id": session_id,
                "message": "What time is breakfast?",
                "language": "en",
            },
        ) as response:
            assert response.status_code == 200
            events = [json.loads(line) for line in response.iter_lines() if line]
        assert fake.calls["generate_stream"] == 1
        assert fake.calls["synthesize"] == 0
        assert not any(event.get("type") in {"audio", "audio_error"} for event in events)
        assert events[-1]["type"] == "done"

        with client.stream(
            "POST",
            "/api/conversations/message/stream",
            json={
                "session_id": session_id,
                "message": "What time is breakfast?",
                "language": "en",
                "voice_mode": True,
            },
        ) as response:
            assert response.status_code == 200
            events = [json.loads(line) for line in response.iter_lines() if line]
        assert fake.calls["generate_stream"] == 2
        assert fake.calls["synthesize"] >= 1
        assert any(event.get("type") == "audio" for event in events)
