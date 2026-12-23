import logging
import os
import random
import time
from collections.abc import Callable
from typing import TypeVar
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

import httpx
from google import genai
from google.genai import errors, types


LOGGER = logging.getLogger(__name__)
T = TypeVar("T")
REQUEST_TIMEOUT_MS = 45_000
MAX_ATTEMPTS = 2
RETRYABLE_STATUS_CODES = {408, 500, 502, 503, 504}


def create_gemini_client(api_key: str, api_version: str | None = None):
    options = {
        "timeout": int(os.getenv("GEMINI_REQUEST_TIMEOUT_MS", str(REQUEST_TIMEOUT_MS))),
        "retry_options": types.HttpRetryOptions(attempts=1),
    }
    if api_version:
        options["api_version"] = api_version
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(**options))


def _status_code(error: Exception) -> int | None:
    code = getattr(error, "code", None)
    if isinstance(code, int):
        return code
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _retryable(error: Exception) -> bool:
    if isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError)):
        return True
    if _is_timeout_error(error):
        return True
    if isinstance(error, errors.APIError):
        return _status_code(error) in RETRYABLE_STATUS_CODES
    return False


def _retry_delay(error: Exception, attempt: int) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    retry_after = headers.get("retry-after") if headers is not None else None
    if retry_after:
        try:
            parsed_seconds = float(retry_after)
            if parsed_seconds >= 0:
                return parsed_seconds if parsed_seconds <= 5.0 else None
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                delay = max((retry_at - datetime.now(timezone.utc)).total_seconds(), 0)
                return delay if delay <= 5.0 else None
            except (TypeError, ValueError, OverflowError):
                pass
    return min(0.5 * (2 ** (attempt - 1)), 2.0) + random.uniform(0, 0.2)


def call_with_retry(operation: Callable[[], T], operation_name: str) -> T:
    attempts_limit = int(os.getenv("GEMINI_MAX_ATTEMPTS", str(MAX_ATTEMPTS)))
    if attempts_limit < 1 or attempts_limit > MAX_ATTEMPTS:
        raise ValueError(f"GEMINI_MAX_ATTEMPTS must be between 1 and {MAX_ATTEMPTS}.")
    for attempt in range(1, attempts_limit + 1):
        try:
            return operation()
        except Exception as error:
            if attempt >= attempts_limit or not _retryable(error):
                LOGGER.error(
                    "Gemini request failed operation=%s attempt=%d category=%s status=%s",
                    operation_name,
                    attempt,
                    type(error).__name__,
                    _status_code(error),
                )
                raise
            delay = _retry_delay(error, attempt)
            if delay is None:
                LOGGER.warning(
                    "Gemini retry skipped operation=%s attempt=%d "
                    "category=%s status=%s reason=retry_after_exceeds_budget",
                    operation_name,
                    attempt,
                    type(error).__name__,
                    _status_code(error),
                )
                raise
            LOGGER.warning(
                "Gemini retry operation=%s attempt=%d category=%s status=%s delay_seconds=%.2f",
                operation_name,
                attempt,
                type(error).__name__,
                _status_code(error),
                delay,
            )
            time.sleep(delay)
    raise RuntimeError("Gemini request failed after bounded retries.")


def _is_timeout_error(error: Exception) -> bool:
    seen = set()
    current = error

    while current is not None and id(current) not in seen:
        seen.add(id(current))

        if isinstance(
            current,
            (httpx.TimeoutException, TimeoutError),
        ):
            return True

        # Google GenAI Interactions API uses its own
        # APITimeoutError exception class.
        if type(current).__name__ == "APITimeoutError":
            return True

        current = (
            getattr(current, "__cause__", None)
            or getattr(current, "__context__", None)
        )

    return False


def gemini_error_category(error: Exception) -> str:
    status = _status_code(error)
    message = str(error).lower()

    if status in (401, 403) or "api key" in message or "authentication" in message:
        return "authentication"

    if status == 429 or "quota" in message or "resource exhausted" in message:
        return "quota"

    if _is_timeout_error(error):
        return "timeout"

    if status in RETRYABLE_STATUS_CODES:
        return "temporary_outage"

    return "provider_error"
