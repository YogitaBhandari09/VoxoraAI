import base64
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.services.gemini_service import GeminiService


def valid_webm() -> bytes:
    return b"\x1aE\xdf\xa3" + bytes(96)


def test_cors_allows_production_frontend_preflight():
    with TestClient(main.app) as client:
        response = client.options(
            "/api/conversations/start",
            headers={
                "Origin": "https://voxora-ai-theta.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == (
        "https://voxora-ai-theta.vercel.app"
    )


def test_transcribe_uploads_audio_uri_and_cleans_up_temp_file(monkeypatch):
    captured = {}

    class Files:
        def upload(self, *, file, config):
            captured["path"] = Path(file)
            captured["upload_bytes"] = captured["path"].read_bytes()
            captured["mime_type"] = config["mime_type"]
            return SimpleNamespace(
                uri="https://files.example/audio",
                mime_type="audio/webm",
                name="files/audio",
            )

        def delete(self, *, name):
            captured["deleted_name"] = name

    class Interactions:
        def create(self, **request):
            captured["request"] = request
            return SimpleNamespace(output_text="Breakfast starts at seven.")

    service = GeminiService.__new__(GeminiService)
    monkeypatch.setattr(
        service,
        "client",
        SimpleNamespace(files=Files(), interactions=Interactions()),
        raising=False,
    )

    transcript = service.transcribe(valid_webm(), "audio/webm;codecs=opus", "Language: en")

    assert transcript == "Breakfast starts at seven."
    assert captured["upload_bytes"] == valid_webm()
    assert captured["mime_type"] == "audio/webm"
    assert captured["request"]["input"][1] == {
        "type": "audio",
        "uri": "https://files.example/audio",
        "mime_type": "audio/webm",
    }
    assert captured["request"]["store"] is False
    assert captured["deleted_name"] == "files/audio"
    assert not captured["path"].exists()


def test_transcription_retries_provider_503_without_reuploading_audio(monkeypatch):
    from google.genai import errors
    from shared import gemini_runtime

    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    retry_delays = []
    monkeypatch.setattr(gemini_runtime.time, "sleep", retry_delays.append)
    calls = {"upload": 0, "transcribe": 0}

    class Files:
        def upload(self, *, file, config):
            calls["upload"] += 1
            assert Path(file).is_file()
            return SimpleNamespace(
                uri="https://files.example/audio",
                mime_type=config["mime_type"],
                name="files/audio",
            )

        def delete(self, *, name):
            assert name == "files/audio"

    class Interactions:
        def create(self, **_request):
            assert _request["store"] is False
            calls["transcribe"] += 1
            if calls["transcribe"] == 1:
                raise errors.ServerError(503, {"error": {"message": "unavailable"}})
            return SimpleNamespace(output_text="Hello.")

    service = GeminiService.__new__(GeminiService)
    monkeypatch.setattr(
        service,
        "client",
        SimpleNamespace(files=Files(), interactions=Interactions()),
        raising=False,
    )

    assert service.transcribe(valid_webm(), "audio/webm", "Language: en") == "Hello."
    assert calls == {"upload": 1, "transcribe": 2}
    assert len(retry_delays) == 1


@pytest.mark.parametrize(
    ("audio", "mime_type", "expected_status"),
    [
        (b"", "audio/webm", 422),
        (b"not audio" * 20, "audio/webm", 422),
        (valid_webm(), "application/octet-stream", 415),
    ],
)
def test_audio_endpoint_rejects_empty_malformed_and_unsupported_audio(
    audio,
    mime_type,
    expected_status,
):
    with TestClient(main.app) as client:
        response = client.post(
            "/api/conversations/audio",
            data={"session_id": "audio-validation-test", "language": "en"},
            files={"audio": ("recording.webm", audio, mime_type)},
        )

    assert response.status_code == expected_status


def test_audio_endpoint_reports_oversized_upload():
    oversized_audio = b"\x1aE\xdf\xa3" + bytes(8 * 1024 * 1024)
    with TestClient(main.app) as client:
        response = client.post(
            "/api/conversations/audio",
            data={"session_id": "audio-size-test", "language": "en"},
            files={"audio": ("recording.webm", oversized_audio, "audio/webm")},
        )

    assert response.status_code == 413
    assert "8 MB" in response.json()["detail"]


def test_audio_endpoint_transcribes_then_generates_response(monkeypatch):
    seen = {}

    class Service:
        def transcribe(self, audio, mime_type, context):
            seen["transcription"] = (audio, mime_type, context)
            return "What time does breakfast start?"

    async def send_message(payload):
        seen["message"] = payload.message
        return {
            "session_id": payload.session_id,
            "response": "Breakfast starts at seven.",
            "intent": "faq",
        }

    monkeypatch.setattr(main, "gemini_service", Service())
    monkeypatch.setattr(main, "send_message", send_message)

    with TestClient(main.app) as client:
        response = client.post(
            "/api/conversations/audio",
            data={"session_id": "voice-turn-test", "language": "en"},
            files={"audio": ("recording.webm", valid_webm(), "audio/webm")},
        )

    assert response.status_code == 200
    assert response.json()["transcript"] == "What time does breakfast start?"
    assert response.json()["response"] == "Breakfast starts at seven."
    assert seen["message"] == "What time does breakfast start?"
    assert seen["transcription"][1] == "audio/webm"


def test_transcribe_maps_mp4_recording_to_supported_m4a_mime(monkeypatch):
    captured = {}

    class Models:
        def generate_content(self, *, model, contents, config):
            captured["part"] = contents[1]
            return SimpleNamespace(text="Hello.")

    service = GeminiService.__new__(GeminiService)
    monkeypatch.setattr(
        service,
        "client",
        SimpleNamespace(models=Models()),
        raising=False,
    )

    mp4_audio = b"\x00\x00\x00\x18ftypmp42" + bytes(100)
    assert service.transcribe(mp4_audio, "audio/mp4", "Language: en") == "Hello."
    assert captured["part"].inline_data.mime_type == "audio/m4a"


def test_synthesize_timeout_is_bounded_and_not_retried(monkeypatch):
    from backend.app.services import gemini_service as service_module

    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    calls = []

    class APITimeoutError(Exception):
        pass

    class Interactions:
        def create(self, **request):
            calls.append(request)
            raise APITimeoutError("timed out")

    service = GeminiService.__new__(GeminiService)
    monkeypatch.setattr(
        service,
        "client",
        SimpleNamespace(interactions=Interactions()),
        raising=False,
    )

    with pytest.raises(APITimeoutError):
        service.synthesize("Welcome.")
    assert len(calls) == 1
    assert calls[0]["timeout"] >= 45.0
    assert service_module.get_tts_timeout_seconds() >= 45.0


def test_speech_endpoint_returns_mocked_tts_audio(monkeypatch):
    class Service:
        def synthesize(self, text):
            assert text == "Welcome."
            return b"mock-wav"

    monkeypatch.setattr(main, "gemini_service", Service())

    with TestClient(main.app) as client:
        response = client.post(
            "/api/speech/synthesize",
            json={"text": "Welcome.", "language": "en"},
        )

    assert response.status_code == 200
    assert base64.b64decode(response.json()["audio_base64"]) == b"mock-wav"


def test_speech_endpoint_returns_safe_error_on_provider_failure(monkeypatch):
    from google.genai import errors

    class Service:
        def synthesize(self, _text):
            assert _text == "Welcome."
            raise errors.ServerError(503, {"error": {"message": "provider details"}})

    monkeypatch.setattr(main, "gemini_service", Service())

    with TestClient(main.app) as client:
        response = client.post(
            "/api/speech/synthesize",
            json={"text": "Welcome.", "language": "en"},
        )

    assert response.status_code == 503
    assert "provider details" not in response.text
