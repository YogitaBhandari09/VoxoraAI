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
    assert (
        "Gemini retry operation=audio_transcription attempt=1 "
        "category=InternalServerError status=503"
    ) in caplog.text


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


def test_gemini_error_categories_are_distinct():
    quota_error = errors.ClientError(429, {"error": {"message": "quota exhausted"}})
    assert gemini_runtime.gemini_error_category(quota_error) == "quota"
    assert gemini_runtime.gemini_error_category(httpx.TimeoutException("deadline")) == "timeout"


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
