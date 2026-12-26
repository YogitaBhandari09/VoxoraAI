"""Regression tests for the classic recorded microphone -> TTS pipeline.

All provider calls are mocked; no Gemini quota is consumed.
"""

import base64
import json

import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from backend.app import main


def valid_wav() -> bytes:
    return b"RIFF" + (100).to_bytes(4, "little") + b"WAVE" + bytes(96)


@pytest.fixture(autouse=True)
def reset_limiters():
    main.api_rate_limiter._hits.clear()
    main.audio_rate_limiter._hits.clear()
    yield
    main.api_rate_limiter._hits.clear()
    main.audio_rate_limiter._hits.clear()


class FakeVoiceGemini:
    def __init__(self, *, synthesize_impl=None):
        self.calls = {"transcribe": 0, "generate_stream": 0, "synthesize": 0}
        self.synthesize_texts = []
        self.synthesize_impl = synthesize_impl

    def configured(self):
        return True

    def transcribe(self, audio, mime_type, context):
        self.calls["transcribe"] += 1
        return "What time is breakfast?"

    def generate_stream(self, prompt):
        self.calls["generate_stream"] += 1
        yield "Breakfast is served "
        yield "from 7:30 AM to 10:30 AM."

    def synthesize(self, text):
        self.calls["synthesize"] += 1
        self.synthesize_texts.append(text)
        if self.synthesize_impl is not None:
            return self.synthesize_impl(text)
        return b"RIFFmock-wav-bytes"


def _audio_stream(client, session_id, *, voice_mode="true", language="en"):
    response = client.post(
        "/api/conversations/audio/stream",
        data={"session_id": session_id, "language": language, "voice_mode": voice_mode},
        files={"audio": ("guest-recording.wav", valid_wav(), "audio/wav")},
    )
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    return response, events


def test_classic_voice_pipeline_transcribes_generates_tts_and_streams_audio_once(monkeypatch):
    fake = FakeVoiceGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    monkeypatch.setenv("TTS_MIN_CHARS", "240")

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _audio_stream(client, start["session_id"])

    assert response.status_code == 200
    assert [e["type"] for e in events][0] == "transcript"
    assert [e["type"] for e in events][-1] == "done"
    assert events[0]["transcript"] == "What time is breakfast?"
    written = "".join(e["text"] for e in events if e["type"] == "text")
    assert written == "Breakfast is served from 7:30 AM to 10:30 AM."
    assert events[-1]["response"] == written

    # Classic voice mode makes exactly one TTS request for one reply.
    assert fake.calls["transcribe"] == 1
    assert fake.calls["generate_stream"] == 1
    assert fake.calls["synthesize"] == 1
    assert fake.synthesize_texts == [written]

    audio_events = [e for e in events if e["type"] == "audio"]
    assert len(audio_events) == 1
    assert audio_events[0]["mime_type"] == "audio/wav"
    assert audio_events[0]["text"] == written
    assert base64.b64decode(audio_events[0]["audio_base64"]) == b"RIFFmock-wav-bytes"


def test_classic_voice_tts_429_quota_emits_audio_error_and_keeps_written_reply(monkeypatch):
    def quota_exhausted(_text):
        raise errors.ClientError(429, {"error": {"message": "quota exceeded"}})

    fake = FakeVoiceGemini(synthesize_impl=quota_exhausted)
    monkeypatch.setattr(main, "gemini_service", fake)
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _audio_stream(client, start["session_id"])

    assert response.status_code == 200
    assert any(e["type"] == "text" for e in events)
    errors_out = [e for e in events if e["type"] == "audio_error"]
    assert len(errors_out) == 1
    assert errors_out[0]["category"] == "quota"
    assert "quota is exhausted" in errors_out[0]["detail"].lower()
    assert not any(e["type"] == "audio" for e in events)
    assert events[-1]["type"] == "done"
    assert "Breakfast" in events[-1]["response"]
    # 429 is not retried and never duplicated.
    assert fake.calls["synthesize"] == 1


def test_classic_voice_tts_503_emits_audio_error_and_keeps_written_reply(monkeypatch):
    def unavailable(_text):
        raise errors.ServerError(503, {"error": {"message": "unavailable"}})

    fake = FakeVoiceGemini(synthesize_impl=unavailable)
    monkeypatch.setattr(main, "gemini_service", fake)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _audio_stream(client, start["session_id"])

    assert response.status_code == 200
    assert any(e["type"] == "text" for e in events)
    errors_out = [e for e in events if e["type"] == "audio_error"]
    assert len(errors_out) == 1
    assert errors_out[0]["category"] == "temporary_outage"
    assert "temporarily unavailable" in errors_out[0]["detail"].lower()
    assert events[-1]["type"] == "done"
    assert "Breakfast" in events[-1]["response"]
    assert fake.calls["synthesize"] == 1


def test_classic_voice_empty_tts_response_reports_audio_error(monkeypatch):
    fake = FakeVoiceGemini(synthesize_impl=lambda _text: None)
    monkeypatch.setattr(main, "gemini_service", fake)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _audio_stream(client, start["session_id"])

    assert response.status_code == 200
    assert any(e["type"] == "text" for e in events)
    errors_out = [e for e in events if e["type"] == "audio_error"]
    assert len(errors_out) == 1
    assert errors_out[0]["category"] == "empty_audio"
    assert "no audio" in errors_out[0]["detail"].lower()
    assert events[-1]["type"] == "done"
    assert fake.calls["synthesize"] == 1


def test_audio_stream_with_voice_mode_false_makes_zero_tts_requests(monkeypatch):
    fake = FakeVoiceGemini()
    monkeypatch.setattr(main, "gemini_service", fake)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"}).json()
        response, events = _audio_stream(client, start["session_id"], voice_mode="false")

    assert response.status_code == 200
    assert fake.calls["transcribe"] == 1
    assert fake.calls["generate_stream"] == 1
    assert fake.calls["synthesize"] == 0
    assert not any(e["type"] in {"audio", "audio_error"} for e in events)
    assert any(e["type"] == "text" for e in events)
    assert events[-1]["type"] == "done"
