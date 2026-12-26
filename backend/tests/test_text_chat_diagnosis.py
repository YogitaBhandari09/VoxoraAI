"""Offline regression tests for the production 'assistant temporarily unavailable' symptom.

All provider calls are mocked; no Gemini API quota is consumed.
"""

import json

import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from backend.app import main
from backend.app.agent import graph as agent_graph


class FakeGemini:
    def __init__(self, stream_impl=None, *, generate_impl=None):
        self.calls = {"transcribe": 0, "generate": 0, "generate_stream": 0, "synthesize": 0}
        self.prompts = []
        self.stream_impl = stream_impl
        self.generate_impl = generate_impl

    def configured(self):
        return True

    def transcribe(self, audio, mime_type, context):
        self.calls["transcribe"] += 1
        return "What time is breakfast?"

    def generate(self, prompt):
        self.calls["generate"] += 1
        self.prompts.append(prompt)
        if self.generate_impl:
            return self.generate_impl(prompt)
        return "Breakfast is served from 7:30 AM to 10:30 AM."

    def generate_stream(self, prompt):
        self.calls["generate_stream"] += 1
        self.prompts.append(prompt)
        if self.stream_impl:
            yield from self.stream_impl(prompt)
        else:
            yield "Breakfast is served "
            yield "from 7:30 AM to 10:30 AM."

    def synthesize(self, text):
        self.calls["synthesize"] += 1
        return b"RIFFfakewav"


@pytest.fixture(autouse=True)
def reset_limiters():
    main.api_rate_limiter._hits.clear()
    main.audio_rate_limiter._hits.clear()
    yield
    main.api_rate_limiter._hits.clear()
    main.audio_rate_limiter._hits.clear()


def _stream(client, session_id, message, language="en", voice_mode=False):
    response = client.post(
        "/api/conversations/message/stream",
        json={
            "session_id": session_id,
            "message": message,
            "language": language,
            "voice_mode": voice_mode,
        },
    )
    return response, [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_conversation_initialization(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    with TestClient(main.app) as client:
        response = client.post("/api/conversations/start", json={"language": "en"})
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"]
    assert "Palm Grove" in body["response"]
    assert fake.calls == {"transcribe": 0, "generate": 0, "generate_stream": 0, "synthesize": 0}


def test_english_text_success_and_persistence(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _stream(client, start["session_id"], "I want to check in")
        history = client.get(f"/api/conversations/{start['session_id']}")

    assert response.status_code == 200
    assert events[-1]["type"] == "done"
    assert any(e.get("type") == "text" for e in events)
    assert fake.calls["generate_stream"] == 1
    assert history.status_code == 200
    assert any(item["role"] == "user" and item["content"] == "I want to check in" for item in history.json()["history"])


def test_hindi_text_success(monkeypatch):
    fake = FakeGemini(stream_impl=lambda _prompt: iter(["नमस्ते, चेक-इन ", "दोपहर 2 बजे से है।"]))
    monkeypatch.setattr(main, "gemini_service", fake)
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "hi"}).json()
        response, events = _stream(client, start["session_id"], "चेक इन का समय क्या है?", language="hi")

    assert response.status_code == 200
    text = "".join(e.get("text", "") for e in events if e.get("type") == "text")
    assert "चेक-इन" in text
    assert events[-1]["type"] == "done"
    assert fake.calls["generate_stream"] == 1


def test_hotel_faq_uses_verified_rag_knowledge(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _stream(client, start["session_id"], "What time is breakfast?")

    assert response.status_code == 200
    assert events[-1]["type"] == "done"
    assert fake.calls["generate_stream"] == 1
    assert "Hotel knowledge:" in fake.prompts[0]
    assert "No hotel knowledge retrieved." not in fake.prompts[0]
    assert "breakfast" in fake.prompts[0].lower()


def test_check_in_enquiry_follows_existing_workflow(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _stream(client, start["session_id"], "I want to check in tomorrow")

    assert response.status_code == 200
    assert events[-1]["type"] == "done"
    assert fake.calls["generate_stream"] == 1
    assert "check-in" in fake.prompts[0].lower() or "check in" in fake.prompts[0].lower()


@pytest.mark.parametrize(
    "provider_error,category,expected_fragment",
    [
        (errors.ClientError(429, {"error": {"message": "quota exceeded"}}), "quota", "usage limit"),
        (errors.ServerError(503, {"error": {"message": "unavailable"}}), "temporary_outage", "temporarily unavailable"),
        (TimeoutError("deadline"), "timeout", "too long"),
    ],
)
def test_provider_errors_are_distinguished_and_streaming_recovers(
    monkeypatch, provider_error, category, expected_fragment
):
    def failing_stream(_prompt):
        raise provider_error
        yield  # pragma: no cover

    fake = FakeGemini(stream_impl=failing_stream)
    monkeypatch.setattr(main, "gemini_service", fake)
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "1")

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _stream(client, start["session_id"], "What is the pool timing?")

    assert response.status_code == 200
    error_events = [e for e in events if e.get("type") == "error"]
    assert len(error_events) == 1
    assert error_events[0]["category"] == category
    assert expected_fragment in error_events[0]["detail"]
    assert events[-1]["type"] == "done"
    # The error text is not streamed as a successful assistant message.
    assert not any(expected_fragment in e.get("text", "") for e in events if e.get("type") == "text")


def test_invalid_session_payload_and_unknown_session(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    with TestClient(main.app) as client:
        invalid = client.post(
            "/api/conversations/message/stream",
            json={"session_id": "s1", "language": "en"},
        )
        assert invalid.status_code == 422
        missing = client.get("/api/conversations/does-not-exist")
        assert missing.status_code == 404
        # An unknown but syntactically valid session still gets a clean response.
        response, events = _stream(client, "fresh-unknown-session", "What time is breakfast?")

    assert response.status_code == 200
    assert events[-1]["type"] == "done"
    assert fake.calls["generate_stream"] == 1


def test_database_persistence_failure_does_not_drop_response(monkeypatch, caplog):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)

    def broken_save(_session_id, _result):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(main, "save_state", broken_save)
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _stream(client, start["session_id"], "What time is breakfast?")

    assert response.status_code == 200
    assert events[-1]["type"] == "done"
    assert any(e.get("type") == "text" for e in events)
    assert "text_turn_state_save_failed" in caplog.text


def test_text_only_mode_makes_zero_transcription_and_tts_calls(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _stream(client, start["session_id"], "What time is breakfast?", voice_mode=False)

    assert response.status_code == 200
    assert events[-1]["type"] == "done"
    assert fake.calls["transcribe"] == 0
    assert fake.calls["synthesize"] == 0
    assert fake.calls["generate_stream"] == 1
    assert not any(e.get("type") == "audio" for e in events)


def test_explicit_voice_mode_still_produces_tts(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    monkeypatch.setenv("TTS_MIN_CHARS", "18")
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _stream(client, start["session_id"], "What time is breakfast?", voice_mode=True)

    assert response.status_code == 200
    assert events[-1]["type"] == "done"
    assert fake.calls["transcribe"] == 0
    assert fake.calls["generate_stream"] == 1
    assert fake.calls["synthesize"] >= 1
    assert any(e.get("type") == "audio" for e in events)


def test_non_streaming_generate_failure_reports_category(monkeypatch):
    fake = FakeGemini(
        generate_impl=lambda _prompt: (_ for _ in ()).throw(
            errors.ClientError(429, {"error": {"message": "quota exceeded"}})
        ),
    )
    monkeypatch.setattr(agent_graph, "gemini", fake)
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "1")
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response = client.post(
            "/api/conversations/message",
            json={"session_id": start["session_id"], "message": "What time is breakfast?", "language": "en"},
        )

    assert response.status_code == 200
    assert "usage limit" in response.json()["response"]
