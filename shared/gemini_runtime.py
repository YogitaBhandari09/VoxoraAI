import logging
import os
import random
import time
from collections.abc import Callable
from typing import TypeVar

import httpx
from google import genai
from google.genai import errors, types


LOGGER = logging.getLogger(__name__)
T = TypeVar("T")
REQUEST_TIMEOUT_MS = 45_000
MAX_ATTEMPTS = 3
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
    if isinstance(error, (httpx.TimeoutException, httpx.TransportError, TimeoutError, ConnectionError)):
        return True
    if isinstance(error, errors.APIError):
        return _status_code(error) in RETRYABLE_STATUS_CODES
    return False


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
            delay = min(0.5 * (2 ** (attempt - 1)), 2.0) + random.uniform(0, 0.2)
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
