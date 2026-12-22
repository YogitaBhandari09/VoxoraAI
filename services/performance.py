import logging
import time
import uuid
from collections.abc import Callable
from typing import TypeVar

import httpx

T = TypeVar("T")
LOGGER = logging.getLogger("resortvoice.performance")
MAX_ATTEMPTS = 2
RETRY_DELAY_SECONDS = 0.4


def _is_retryable(error: Exception) -> bool:
    status = getattr(error, "code", None)
    if not isinstance(status, int):
        status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status in (408, 429) or 500 <= status <= 599
    return isinstance(
        error,
        (httpx.TimeoutException, httpx.NetworkError, TimeoutError, ConnectionError),
    )


def run_timed_stage(
    stage: str,
    operation: Callable[[], T],
    turn_id: str | None = None,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    retry_delay_seconds: float = RETRY_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least one.")

    correlation_id = turn_id or uuid.uuid4().hex
    started_at = time.perf_counter()
    retry_wait_seconds = 0.0

    for attempt in range(1, max_attempts + 1):
        attempt_started_at = time.perf_counter()
        try:
            result = operation()
        except Exception as error:
            attempt_ms = round((time.perf_counter() - attempt_started_at) * 1000)
            if attempt < max_attempts and _is_retryable(error):
                wait_seconds = retry_delay_seconds * (2 ** (attempt - 1))
                retry_wait_seconds += wait_seconds
                LOGGER.warning(
                    "timing stage=%s turn_id=%s attempt=%d/%d outcome=retrying "
                    "attempt_ms=%d retry_wait_ms=%d error_type=%s",
                    stage,
                    correlation_id,
                    attempt,
                    max_attempts,
                    attempt_ms,
                    round(wait_seconds * 1000),
                    type(error).__name__,
                )
                sleep(wait_seconds)
                continue

            LOGGER.info(
                "timing stage=%s turn_id=%s outcome=failed duration_ms=%d "
                "attempts=%d retries=%d retry_wait_ms=%d error_type=%s",
                stage,
                correlation_id,
                round((time.perf_counter() - started_at) * 1000),
                attempt,
                attempt - 1,
                round(retry_wait_seconds * 1000),
                type(error).__name__,
            )
            raise

        LOGGER.info(
            "timing stage=%s turn_id=%s outcome=success duration_ms=%d "
            "attempts=%d retries=%d retry_wait_ms=%d",
            stage,
            correlation_id,
            round((time.perf_counter() - started_at) * 1000),
            attempt,
            attempt - 1,
            round(retry_wait_seconds * 1000),
        )
        return result

    raise RuntimeError("Timed stage exited without a result.")


def log_turn_total(turn_id: str, started_at: float, outcome: str) -> None:
    LOGGER.info(
        "timing stage=turn_total turn_id=%s outcome=%s duration_ms=%d",
        turn_id,
        outcome,
        round((time.perf_counter() - started_at) * 1000),
    )
