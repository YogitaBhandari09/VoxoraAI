import httpx
import pytest
from google.genai import errors

from shared import gemini_runtime


def test_retry_policy_retries_transient_failures_with_bounded_attempts(monkeypatch):
    attempts = []
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(gemini_runtime.time, "sleep", lambda delay: None)
    monkeypatch.setattr(gemini_runtime.random, "uniform", lambda _low, _high: 0)

    def operation():
        attempts.append(1)
        if len(attempts) < 2:
            raise httpx.ConnectError("connection unavailable")
        return "ok"

    assert gemini_runtime.call_with_retry(operation, "test") == "ok"
    assert len(attempts) == 2


def test_retry_policy_retries_503_then_succeeds(monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(gemini_runtime.time, "sleep", lambda _delay: None)
    attempts = 0

    def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise errors.ServerError(503, {"error": {"message": "unavailable"}})
        return "transcribed"

    assert gemini_runtime.call_with_retry(operation, "audio_transcription") == "transcribed"
    assert attempts == 2


def test_retry_policy_retries_non_sdk_internal_server_error(monkeypatch, caplog):
    class InternalServerError(Exception):
        def __init__(self, status_code):
            self.code = status_code
            super().__init__(f"InternalServerError status={status_code}")

    monkeypatch.delenv("GEMINI_MAX_ATTEMPTS", raising=False)
    monkeypatch.setattr(gemini_runtime.time, "sleep", lambda _delay: None)
    attempts = 0

    def operation():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise InternalServerError(503)
        return "transcribed"

    assert gemini_runtime.call_with_retry(operation, "audio_transcription") == "transcribed"
    assert attempts == 2
    assert "Gemini retry operation=audio_transcription attempt=1" in caplog.text
    assert "category=temporary_outage" in caplog.text
    assert "status=503" in caplog.text
    assert "error_type=InternalServerError" in caplog.text
    assert "elapsed_ms=" in caplog.text


def test_retry_policy_stops_after_bounded_503_attempts(monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(gemini_runtime.time, "sleep", lambda _delay: None)
    attempts = 0

    def operation():
        nonlocal attempts
        attempts += 1
        raise errors.ServerError(503, {"error": {"message": "unavailable"}})

    with pytest.raises(errors.ServerError):
        gemini_runtime.call_with_retry(operation, "audio_transcription")
    assert attempts == 2


def test_retry_policy_respects_retry_after_beyond_budget(monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    attempts = []
    sleeps = []
    response = httpx.Response(
        503,
        headers={"retry-after": "30"},
        request=httpx.Request("POST", "https://example.test"),
    )
    error = errors.ServerError(
        503,
        {"error": {"message": "unavailable"}},
        response=response,
    )

    def operation():
        attempts.append(1)
        raise error

    monkeypatch.setattr(gemini_runtime.time, "sleep", sleeps.append)
    with pytest.raises(errors.ServerError):
        gemini_runtime.call_with_retry(operation, "audio_transcription")
    assert len(attempts) == 1
    assert sleeps == []


def test_retry_policy_does_not_retry_non_transient_errors():
    attempts = []

    def operation():
        attempts.append(1)
        raise ValueError("invalid model or credentials")

    with pytest.raises(ValueError):
        gemini_runtime.call_with_retry(operation, "test")
    assert len(attempts) == 1


def test_retry_policy_does_not_retry_quota_exhaustion():
    attempts = []

    def operation():
        attempts.append(1)
        raise errors.ClientError(429, {"error": {"message": "quota exhausted"}})

    with pytest.raises(errors.ClientError):
        gemini_runtime.call_with_retry(operation, "test")
    assert len(attempts) == 1


def test_client_timeout_and_sdk_retries_are_explicit(monkeypatch):
    monkeypatch.delenv("GEMINI_REQUEST_TIMEOUT_MS", raising=False)
    
    captured = {}

    class Client:
        def __init__(self, *, api_key, http_options):
            captured["api_key"] = api_key
            captured["http_options"] = http_options

    monkeypatch.setattr(gemini_runtime.genai, "Client", Client)
    gemini_runtime.create_gemini_client("not-printed", api_version="v1beta")

    assert captured["http_options"].timeout == 45_000
    assert captured["http_options"].retry_options.attempts == 1
    assert captured["http_options"].api_version == "v1beta"


def test_status_code_attribute_on_interactions_errors_is_classified_and_retried(monkeypatch):
    class InteractionServerError(Exception):
        def __init__(self, status_code):
            self.status_code = status_code
            self.headers = {"retry-after": "30"}
            super().__init__("unavailable")

    error = InteractionServerError(503)
    assert gemini_runtime._status_code(error) == 503
    assert gemini_runtime.gemini_error_category(error) == "temporary_outage"
    assert gemini_runtime._diagnostic_metadata(error)["retry_after"] == "30"

    quota_error = InteractionServerError(429)
    assert gemini_runtime.gemini_error_category(quota_error) == "quota"


def test_retry_timeouts_can_be_disabled_for_tts(monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")

    class APITimeoutError(Exception):
        pass

    attempts = []

    def operation():
        attempts.append(1)
        raise APITimeoutError("timed out")

    with pytest.raises(APITimeoutError):
        gemini_runtime.call_with_retry(
            operation, "text_to_speech", retry_timeouts=False
        )
    assert len(attempts) == 1


def test_gemini_error_categories_are_distinct():
    quota_error = errors.ClientError(429, {"error": {"message": "quota exhausted"}})
    assert gemini_runtime.gemini_error_category(quota_error) == "quota"
    assert gemini_runtime.gemini_error_category(httpx.TimeoutException("deadline")) == "timeout"
    assert gemini_runtime.gemini_error_category(errors.ServerError(503, {"error": {"message": "unavailable"}})) == "temporary_outage"


def test_empty_transcript_runtime_error_is_provider_error_category():
    err = RuntimeError("Gemini returned an empty transcript from inline audio transcription (finish_reasons=['STOP'], block_reason=none).")
    assert gemini_runtime.gemini_error_category(err) == "provider_error"


def test_call_stream_with_retry_retries_before_first_chunk_and_closes_stream(
    monkeypatch, caplog
):
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(gemini_runtime.time, "sleep", lambda _delay: None)
    closed = []
    attempts = 0

    def factory():
        nonlocal attempts
        attempts += 1
        attempt = attempts

        def stream():
            try:
                if attempt == 1:
                    response = httpx.Response(
                        503,
                        headers={"x-request-id": "stream-req", "retry-after": "1"},
                        request=httpx.Request("POST", "https://example.test"),
                    )
                    raise errors.ServerError(
                        503,
                        {"error": {"message": "unavailable"}},
                        response=response,
                    )
                yield "ok"
            finally:
                closed.append(attempt)

        return stream()

    with caplog.at_level("WARNING", logger="shared.gemini_runtime"):
        assert list(gemini_runtime.call_stream_with_retry(factory, "test_stream")) == ["ok"]

    assert attempts == 2
    assert closed == [1, 2]
    assert "Gemini stream retry operation=test_stream attempt=1" in caplog.text
    assert "category=temporary_outage" in caplog.text
    assert "status=503" in caplog.text
    assert "request_id=stream-req" in caplog.text
    assert "retry_after=1" in caplog.text


def test_call_stream_with_retry_never_retries_after_first_chunk(monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(gemini_runtime.time, "sleep", lambda _delay: None)
    attempts = 0

    def factory():
        nonlocal attempts
        attempts += 1

        def stream():
            yield "partial"
            raise errors.ServerError(503, {"error": {"message": "unavailable"}})

        return stream()

    received = []
    with pytest.raises(errors.ServerError):
        for item in gemini_runtime.call_stream_with_retry(factory, "test_stream"):
            received.append(item)

    assert attempts == 1
    assert received == ["partial"]


def test_retry_policy_retries_timeout_and_connection_errors(monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(gemini_runtime.time, "sleep", lambda _delay: None)
    for transient_error in (
        httpx.ReadTimeout("deadline"),
        httpx.ConnectError("connection unavailable"),
    ):
        attempts = 0

        def operation():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise transient_error
            return "ok"

        assert gemini_runtime.call_with_retry(operation, "audio_transcription") == "ok"
        assert attempts == 2
