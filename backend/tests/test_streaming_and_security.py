import base64
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app import main
from backend.app.agent.graph import classify_intent
from backend.app.services.gemini_service import GeminiService
from backend.app.services.rate_limiter import SlidingWindowRateLimiter
from backend.app.services.sentence_splitter import SentenceBuffer


def valid_webm() -> bytes:
    return b"\x1aE\xdf\xa3" + bytes(96)


def test_sentence_buffer_splits_english_and_hindi_without_breaking_abbreviations():
    buf = SentenceBuffer(min_chars=18)
    out = buf.push("Breakfast is served from 7:00 a.m. to 10:30 daily. ")
    out += buf.push("The pool opens at 6.5 hours after midnight. ")
    assert out == [
        "Breakfast is served from 7:00 a.m. to 10:30 daily.",
        "The pool opens at 6.5 hours after midnight.",
    ]
    assert buf.flush() == ""

    hi_buf = SentenceBuffer(min_chars=10)
    hi_out = hi_buf.push("नाश्ता सुबह सात बजे शुरू होता है। ")
    assert hi_out == ["नाश्ता सुबह सात बजे शुरू होता है।"]


def test_sentence_buffer_merges_short_leading_fragments():
    buf = SentenceBuffer(min_chars=18)
    out = buf.push("Yes. We have a heated infinity pool open daily. ")
    assert out == ["Yes. We have a heated infinity pool open daily."]


def test_rate_limiter_enforces_window_per_key():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    assert limiter.allow("ip-1")[0] is True
    assert limiter.allow("ip-1")[0] is True
    allowed, retry_after = limiter.allow("ip-1")
    assert allowed is False
    assert retry_after >= 1
    assert limiter.allow("ip-2")[0] is True


def test_security_headers_present_on_health():
    with TestClient(main.app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_classify_intent_avoids_partial_word_false_positives():
    state = {"message": "I visited yesterday and loved the eyes-friendly lighting", "guest_information": {}}
    assert classify_intent(state)["current_intent"] == "faq"

    state_yes = {"message": "Yes", "guest_information": {}}
    assert classify_intent(state_yes)["current_intent"] == "faq"

    state_booking_yes = {"message": "Yes", "guest_information": {"check_in": "2027-03-10"}}
    assert classify_intent(state_booking_yes)["current_intent"] == "create_reservation"


def test_transcribe_uses_inline_fast_path_for_small_audio(monkeypatch):
    from backend.app.services import gemini_service as service_module

    monkeypatch.setattr(service_module, "GEMINI_AUDIO_MODEL", "gemini-helium", raising=False)
    called = {"upload": False, "generate_content": False, "config": None, "model": None}

    class Models:
        def generate_content(self, *, model, contents, config):
            called["generate_content"] = True
            called["model"] = model
            called["contents"] = contents
            called["config"] = config
            return SimpleNamespace(text="Do you have a pool?")

    class Files:
        def upload(self, **_kwargs):
            called["upload"] = True
            raise AssertionError("files.upload should not be called for small audio")

    service = GeminiService.__new__(GeminiService)
    monkeypatch.setattr(
        service,
        "client",
        SimpleNamespace(models=Models(), files=Files()),
        raising=False,
    )

    transcript = service.transcribe(valid_webm(), "audio/webm;codecs=opus", "Conversation language: en")
    assert transcript == "Do you have a pool?"
    assert called["generate_content"] is True
    assert called["upload"] is False
    # SDK compatibility: uses models.generate_content with [prompt, Part.from_bytes]
    assert len(called["contents"]) == 2
    part = called["contents"][1]
    assert getattr(part, "inline_data", None) is not None
    assert part.inline_data.mime_type == "audio/webm"
    # Helium config: MINIMAL thinking, no thinking_budget, no temperature
    assert called["config"].thinking_config.thinking_level == "MINIMAL"
    assert getattr(called["config"].thinking_config, "thinking_budget", None) is None
    assert getattr(called["config"], "temperature", None) is None


def test_audio_stream_endpoint_emits_transcript_text_audio_and_done(monkeypatch):
    class Service:
        def configured(self):
            return True

        def transcribe(self, audio, mime_type, context):
            return "What time does breakfast start?"

        def generate_stream(self, prompt):
            yield "Breakfast is served from seven thirty until ten thirty. "
            yield "We serve both Indian and continental dishes."

        def synthesize(self, text):
            return f"wav:{text[:8]}".encode("utf-8")

    monkeypatch.setattr(main, "gemini_service", Service())

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]

        response = client.post(
            "/api/conversations/audio/stream",
            data={"session_id": session_id, "language": "en", "voice_mode": "true"},
            files={"audio": ("recording.webm", valid_webm(), "audio/webm")},
        )

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    event_types = [e["type"] for e in events]
    assert event_types[0] == "transcript"
    assert "text" in event_types
    assert "audio" in event_types
    assert event_types[-1] == "done"

    audio_events = [e for e in events if e["type"] == "audio"]
    assert len(audio_events) >= 1
    assert base64.b64decode(audio_events[0]["audio_base64"]).startswith(b"wav:")
    assert events[-1]["transcript"] == "What time does breakfast start?"
    assert "timings_ms" in events[-1]
    assert "transcription_ms" in events[-1]["timings_ms"]


def test_audio_stream_quota_error_circuits_remaining_tts_chunks(monkeypatch):
    from google.genai import errors

    tts_calls = 0

    class Service:
        def configured(self):
            return True

        def transcribe(self, audio, mime_type, context):
            return "Tell me about the resort."

        def generate_stream(self, prompt):
            yield "First long sentence about the resort pool and garden views. " * 5
            yield "Second long sentence about dining and spa services. " * 5

        def synthesize(self, text):
            nonlocal tts_calls
            tts_calls += 1
            raise errors.ClientError(429, {"error": {"message": "quota exceeded"}})

    monkeypatch.setenv("TTS_MIN_CHARS", "60")
    monkeypatch.setattr(main, "gemini_service", Service())

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]

        response = client.post(
            "/api/conversations/audio/stream",
            data={"session_id": session_id, "language": "en", "voice_mode": "true"},
            files={"audio": ("recording.webm", valid_webm(), "audio/webm")},
        )

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert any(e["type"] == "audio_error" and e["category"] == "quota" for e in events)
    assert events[-1]["type"] == "done"
    assert tts_calls == 1


def test_tts_executor_shutdown_does_not_block_on_stuck_future():
    import threading
    import time

    release = threading.Event()
    executor = main._get_tts_executor()
    future = executor.submit(release.wait, 5.0)
    started = time.perf_counter()
    try:
        main._shutdown_tts_executor()
        elapsed = time.perf_counter() - started
        assert elapsed < 0.5
        assert not future.done()
    finally:
        release.set()
