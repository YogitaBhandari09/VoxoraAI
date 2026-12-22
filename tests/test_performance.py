import logging

import pytest

from services.performance import run_timed_stage


class TemporaryServerError(Exception):
    code = 503


def test_timed_stage_retries_once_and_logs_retry_time(caplog):
    calls = 0
    waits = []

    def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TemporaryServerError("private request text should not be logged")
        return "completed"

    with caplog.at_level(logging.INFO, logger="resortvoice.performance"):
        result = run_timed_stage(
            "text_generation",
            operation,
            "safe-turn-id",
            retry_delay_seconds=0.1,
            sleep=waits.append,
        )

    assert result == "completed"
    assert calls == 2
    assert waits == [0.1]
    assert "retries=1" in caplog.text
    assert "retry_wait_ms=100" in caplog.text
    assert "private request text" not in caplog.text


def test_timed_stage_does_not_retry_non_transient_errors():
    calls = 0

    def operation():
        nonlocal calls
        calls += 1
        error = RuntimeError("bad request")
        error.code = 400
        raise error

    with pytest.raises(RuntimeError, match="bad request"):
        run_timed_stage("text_generation", operation, "safe-turn-id", sleep=lambda _: None)

    assert calls == 1
