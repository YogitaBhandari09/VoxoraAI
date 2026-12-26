import logging
import os
import random
import time
from collections.abc import Callable, Iterable, Iterator
from typing import TypeVar
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

import httpx
from google import genai
from google.genai import types


LOGGER = logging.getLogger(__name__)
T = TypeVar("T")
REQUEST_TIMEOUT_MS = 45_000
MAX_ATTEMPTS = 2
RETRYABLE_STATUS_CODES = {408, 500, 502, 503, 504}


def create_gemini_client(api_key: str, api_version: str | None = None):
    timeout_ms = int(os.getenv("GEMINI_REQUEST_TIMEOUT_MS", str(REQUEST_TIMEOUT_MS)))
    options = {
        "timeout": timeout_ms,
        "retry_options": types.HttpRetryOptions(attempts=1),
    }
    if api_version:
        options["api_version"] = api_version
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(**options))
    # Disable hidden retries on the Interactions sub-client so bounded retries
    # are controlled exclusively by call_with_retry().
    if hasattr(client, "interactions"):
        sdk_cfg = getattr(client.interactions, "sdk_configuration", None)
        retry_cfg = getattr(sdk_cfg, "retry_config", None) if sdk_cfg is not None else None
        if retry_cfg is not None:
            retry_cfg.max_retries = 0
            retry_cfg.retry_connection_errors = False
    return client


def _error_headers(error: Exception):
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        headers = getattr(error, "headers", None)
    if headers is None:
        raw_response = getattr(error, "raw_response", None)
        headers = getattr(raw_response, "headers", None) if raw_response is not None else None
    return headers


def _header_value(headers, *names: str) -> str | None:
    if headers is None:
        return None
    for name in names:
        try:
            value = headers.get(name)
        except Exception:
            value = None
        if value:
            return str(value)
    try:
        lowered = {str(key).lower(): value for key, value in headers.items()}
    except Exception:
        return None
    for name in names:
        value = lowered.get(name.lower())
        if value:
            return str(value)
    return None


def _diagnostic_metadata(error: Exception) -> dict[str, str | int | None]:
    headers = _error_headers(error)
    retry_after = _header_value(headers, "retry-after")
    request_id = _header_value(
        headers,
        "x-request-id",
        "request-id",
        "x-goog-request-id",
        "grpc-metadata-x-request-id",
        "x-cloud-trace-context",
    )
    if request_id is None:
        attr_request_id = getattr(error, "request_id", None)
        if isinstance(attr_request_id, str) and attr_request_id:
            request_id = attr_request_id
    status = _status_code(error)
    return {
        "status": status,
        "retry_after": retry_after,
        "request_id": request_id,
        "error_type": type(error).__name__,
        "category": gemini_error_category(error),
    }


def _status_code(error: Exception) -> int | None:
    code = getattr(error, "code", None)
    if isinstance(code, int):
        return code
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    status = getattr(error, "status_code", None)
    return status if isinstance(status, int) else None


def _retryable(error: Exception) -> bool:
    if isinstance(error, (httpx.TransportError, TimeoutError, ConnectionError)):
        return True
    if _is_timeout_error(error):
        return True
    return _status_code(error) in RETRYABLE_STATUS_CODES


def _retry_delay(error: Exception, attempt: int) -> float | None:
    headers = _error_headers(error)
    retry_after = _header_value(headers, "retry-after")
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


def _attempts_limit() -> int:
    attempts_limit = int(os.getenv("GEMINI_MAX_ATTEMPTS", str(MAX_ATTEMPTS)))
    if attempts_limit < 1 or attempts_limit > MAX_ATTEMPTS:
        raise ValueError(f"GEMINI_MAX_ATTEMPTS must be between 1 and {MAX_ATTEMPTS}.")
    return attempts_limit


def _close_iterator(iterator) -> None:
    close = getattr(iterator, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def call_with_retry(
    operation: Callable[[], T],
    operation_name: str,
    *,
    retry_timeouts: bool = True,
) -> T:
    attempts_limit = _attempts_limit()
    for attempt in range(1, attempts_limit + 1):
        started = time.perf_counter()
        try:
            return operation()
        except Exception as error:
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            meta = _diagnostic_metadata(error)
            timeout_blocked = not retry_timeouts and _is_timeout_error(error)
            if attempt >= attempts_limit or not _retryable(error) or timeout_blocked:
                LOGGER.error(
                    "Gemini request failed operation=%s attempt=%d category=%s "
                    "status=%s error_type=%s retry_after=%s request_id=%s elapsed_ms=%d",
                    operation_name,
                    attempt,
                    meta["category"],
                    meta["status"],
                    meta["error_type"],
                    meta["retry_after"],
                    meta["request_id"],
                    elapsed_ms,
                )
                raise
            delay = _retry_delay(error, attempt)
            if delay is None:
                LOGGER.warning(
                    "Gemini retry skipped operation=%s attempt=%d "
                    "category=%s status=%s error_type=%s retry_after=%s request_id=%s "
                    "elapsed_ms=%d reason=retry_after_exceeds_budget",
                    operation_name,
                    attempt,
                    meta["category"],
                    meta["status"],
                    meta["error_type"],
                    meta["retry_after"],
                    meta["request_id"],
                    elapsed_ms,
                )
                raise
            LOGGER.warning(
                "Gemini retry operation=%s attempt=%d category=%s status=%s "
                "error_type=%s retry_after=%s request_id=%s elapsed_ms=%d delay_seconds=%.2f",
                operation_name,
                attempt,
                meta["category"],
                meta["status"],
                meta["error_type"],
                meta["retry_after"],
                meta["request_id"],
                elapsed_ms,
                delay,
            )
            time.sleep(delay)
    raise RuntimeError("Gemini request failed after bounded retries.")


def call_stream_with_retry(
    stream_factory: Callable[[], Iterable[T]],
    operation_name: str,
    *,
    retry_timeouts: bool = True,
) -> Iterator[T]:
    """Iterate a streaming API, retrying only before the first item is emitted.

    SDK streaming methods are lazy generators, so HTTP failures surface while
    iterating, not when the generator object is created. Once an item has been
    yielded we must never retry because the caller already received partial
    output.
    """
    attempts_limit = _attempts_limit()
    for attempt in range(1, attempts_limit + 1):
        started = time.perf_counter()
        iterator = None
        emitted = False
        try:
            stream = stream_factory()
            iterator = iter(stream)
            while True:
                try:
                    item = next(iterator)
                except StopIteration:
                    return
                emitted = True
                yield item
        except Exception as error:
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            _close_iterator(iterator)
            iterator = None
            meta = _diagnostic_metadata(error)
            timeout_blocked = not retry_timeouts and _is_timeout_error(error)
            if emitted:
                LOGGER.error(
                    "Gemini stream failed operation=%s attempt=%d stage=after_first_token "
                    "partial=true category=%s status=%s error_type=%s retry_after=%s "
                    "request_id=%s elapsed_ms=%d",
                    operation_name,
                    attempt,
                    meta["category"],
                    meta["status"],
                    meta["error_type"],
                    meta["retry_after"],
                    meta["request_id"],
                    elapsed_ms,
                )
                raise
            if attempt >= attempts_limit or not _retryable(error) or timeout_blocked:
                LOGGER.error(
                    "Gemini stream failed operation=%s attempt=%d stage=before_first_token "
                    "partial=false category=%s status=%s error_type=%s retry_after=%s "
                    "request_id=%s elapsed_ms=%d",
                    operation_name,
                    attempt,
                    meta["category"],
                    meta["status"],
                    meta["error_type"],
                    meta["retry_after"],
                    meta["request_id"],
                    elapsed_ms,
                )
                raise
            delay = _retry_delay(error, attempt)
            if delay is None:
                LOGGER.warning(
                    "Gemini stream retry skipped operation=%s attempt=%d "
                    "stage=before_first_token partial=false category=%s status=%s "
                    "error_type=%s retry_after=%s request_id=%s elapsed_ms=%d "
                    "reason=retry_after_exceeds_budget",
                    operation_name,
                    attempt,
                    meta["category"],
                    meta["status"],
                    meta["error_type"],
                    meta["retry_after"],
                    meta["request_id"],
                    elapsed_ms,
                )
                raise
            LOGGER.warning(
                "Gemini stream retry operation=%s attempt=%d stage=before_first_token "
                "partial=false category=%s status=%s error_type=%s retry_after=%s "
                "request_id=%s elapsed_ms=%d delay_seconds=%.2f",
                operation_name,
                attempt,
                meta["category"],
                meta["status"],
                meta["error_type"],
                meta["retry_after"],
                meta["request_id"],
                elapsed_ms,
                delay,
            )
            time.sleep(delay)
        finally:
            if iterator is not None:
                _close_iterator(iterator)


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


def gemini_error_metadata(error: Exception) -> dict[str, str | int | None]:
    """Return safe diagnostic metadata for logs (no messages or payloads)."""
    return _diagnostic_metadata(error)


def safe_generation_error_message(category: str, *, partial: bool = False) -> str:
    """Return a distinct, guest-facing message for text generation failures.

    The message never contains provider payloads, keys, transcripts or stack
    traces. Distinguishing quota, outages and timeouts avoids showing the same
    generic "temporarily unavailable" line for every failure.
    """

    if partial:
        return "The assistant's response was interrupted. Please try again."
    return {
        "quota": (
            "The online assistant has reached its current usage limit. "
            "Please wait a moment and try again, or ask our front desk."
        ),
        "timeout": (
            "The online assistant took too long to respond. "
            "Please try again or ask our front desk."
        ),
        "authentication": (
            "The online assistant is not configured right now. "
            "Please ask our front desk."
        ),
        "temporary_outage": (
            "I am sorry, the online assistant is temporarily unavailable. "
            "Please try again or ask our front desk."
        ),
    }.get(
        category,
        "I am sorry, the online assistant could not answer right now. "
        "Please try again or ask our front desk.",
    )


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
