"""Local mocked latency benchmark for the Live voice backend.

IMPORTANT: This makes ZERO calls to Google. The Live provider is faked in-process
and the REST serialization path uses httpx.MockTransport, so the numbers below are
local/mocked timings only and must never be presented as real Gemini/provider
benchmarks or real WebRTC/network latency.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe backend\\scripts\\live_mock_benchmark.py
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEMP_DIR = tempfile.TemporaryDirectory(
    prefix="voxora-live-mock-bench-", ignore_cleanup_errors=True
)
os.environ["DATABASE_URL"] = f"sqlite:///{Path(TEMP_DIR.name) / 'benchmark.db'}"
os.environ["LIVE_VOICE_ENABLED"] = "true"
os.environ["GEMINI_API_KEY"] = "local-benchmark-fake-key-not-sent"
os.environ["GEMINI_LIVE_MODEL"] = "gemini-live-1"
os.environ["RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ["AUDIO_RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ["RAG_USE_SEMANTIC"] = "false"
os.environ["LIVE_TOKEN_TTL_SECONDS"] = "1800"

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.app import main  # noqa: E402
from backend.app.api import live as live_api  # noqa: E402
from backend.app.core.config import LiveSettings  # noqa: E402
from backend.app.services.live_provider import LiveProviderClient  # noqa: E402
from backend.app.services.live_sessions import registry  # noqa: E402

ORIGIN = {"Origin": "http://localhost:5173"}
ITERATIONS = int(os.environ.get("LIVE_BENCH_ITERATIONS", "25"))


class FakeLiveProvider:
    """In-process stand-in for the REST provider; never touches the network."""

    next_token = 0

    def __init__(self, settings):
        self.settings = settings

    def create_interaction(self, *, system_instruction, tools, language):
        return {"id": "bench-interaction", "model": self.settings.model}

    def mint_auth_token(self, interaction_id, *, ttl_seconds=None):
        type(self).next_token += 1
        return {
            "auth_token": "auth_tokens/" + f"{type(self).next_token:064x}",
            "expires_at": "2035-01-01T00:00:00Z",
        }

    def revoke_auth_token(self, interaction_id, auth_token):
        return None


def _stats(samples_ms: list[float]) -> dict:
    ordered = sorted(samples_ms)
    index = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return {
        "iterations": len(ordered),
        "min_ms": round(ordered[0], 3),
        "median_ms": round(statistics.median(ordered), 3),
        "p95_ms": round(ordered[index], 3),
        "max_ms": round(ordered[-1], 3),
    }


def _measure(function) -> float:
    started = time.perf_counter()
    function()
    return (time.perf_counter() - started) * 1000


def main_benchmark() -> dict:
    registry.clear()
    live_api.provider_factory = lambda settings: FakeLiveProvider(settings)
    check_in = (date.today() + timedelta(days=45)).isoformat()
    check_out = (date.today() + timedelta(days=47)).isoformat()

    samples: dict[str, list[float]] = {
        "create_call_endpoint_ms": [],
        "tool_availability_endpoint_ms": [],
        "tool_rag_endpoint_ms": [],
        "transcript_save_endpoint_ms": [],
        "end_call_endpoint_ms": [],
    }

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]

        for index in range(ITERATIONS):
            created = {}

            def create_call():
                response = client.post(
                    "/api/live/calls",
                    json={"session_id": session_id, "language": "en"},
                    headers=ORIGIN,
                )
                response.raise_for_status()
                created.update(response.json())

            samples["create_call_endpoint_ms"].append(_measure(create_call))
            call = created
            headers = {"X-Call-Token": call["call_token"], **ORIGIN}

            def availability():
                response = client.post(
                    f"/api/live/calls/{call['call_id']}/tools/check_room_availability",
                    json={
                        "tool_call_id": f"bench-avail-{index}",
                        "arguments": {
                            "check_in": check_in,
                            "check_out": check_out,
                            "guests": 2,
                        },
                    },
                    headers=headers,
                )
                response.raise_for_status()
                assert response.json()["is_error"] is False

            samples["tool_availability_endpoint_ms"].append(_measure(availability))

            def rag():
                response = client.post(
                    f"/api/live/calls/{call['call_id']}/tools/search_hotel_information",
                    json={
                        "tool_call_id": f"bench-rag-{index}",
                        "arguments": {"query": "What time is check-in and breakfast?"},
                    },
                    headers=headers,
                )
                response.raise_for_status()
                assert response.json()["is_error"] is False

            samples["tool_rag_endpoint_ms"].append(_measure(rag))

            def transcript():
                response = client.post(
                    f"/api/live/calls/{call['call_id']}/transcripts",
                    json={
                        "messages": [
                            {
                                "transcript_id": f"bench-u-{index}",
                                "role": "user",
                                "content": "What time is check-in?",
                            },
                            {
                                "transcript_id": f"bench-a-{index}",
                                "role": "assistant",
                                "content": "Check-in is at 2 PM.",
                            },
                        ]
                    },
                    headers=headers,
                )
                response.raise_for_status()

            samples["transcript_save_endpoint_ms"].append(_measure(transcript))

            def end_call():
                response = client.post(
                    f"/api/live/calls/{call['call_id']}/end", headers=headers
                )
                response.raise_for_status()

            samples["end_call_endpoint_ms"].append(_measure(end_call))

    return {name: _stats(values) for name, values in samples.items()}


def provider_rest_benchmark() -> dict:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1beta/interactions":
            return httpx.Response(200, json={"id": "interactions/bench-interaction"})
        if request.method == "POST" and request.url.path.endswith("/auth_tokens"):
            return httpx.Response(
                200,
                json={
                    "auth_token": "auth_tokens/" + "b" * 64,
                    "expires_at": "2035-01-01T00:00:00Z",
                },
            )
        return httpx.Response(200, json={})

    settings = LiveSettings(
        enabled=True,
        model="gemini-live-1",
        voice="Kore",
        thinking_level="minimal",
        api_key="local-benchmark-fake-key-not-sent",
        token_ttl_seconds=1800,
        max_call_seconds=3600,
        max_active_calls=20,
        max_tool_calls=80,
        max_transcript_entries=400,
        max_reconnects=20,
        confirmation_ttl_seconds=300,
        history_limit=10,
        request_timeout_seconds=5.0,
    )
    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    provider = LiveProviderClient(settings=settings, http_client=mock_http)

    def one_round() -> None:
        interaction = provider.create_interaction(
            system_instruction="benchmark",
            tools=[{"type": "function", "name": "search_hotel_information"}],
            language="en",
        )
        provider.mint_auth_token(interaction["id"])

    samples = [_measure(one_round) for _ in range(max(25, ITERATIONS * 2))]
    mock_http.close()
    return {"provider_rest_mocked_http_create_and_mint_ms": _stats(samples)}


def run() -> dict:
    report = {
        "label": "LOCAL MOCKED BENCHMARK - no Gemini/provider network calls",
        "note": (
            "Fake in-process Live provider plus httpx.MockTransport for REST "
            "serialization. TestClient overhead and local SQLite/RAG lookup are "
            "included. These are NOT real Gemini, network, WebRTC or browser "
            "playback benchmarks."
        ),
        "model_configured": os.environ["GEMINI_LIVE_MODEL"],
        "python": sys.version.split()[0],
        "results": {
            **main_benchmark(),
            **provider_rest_benchmark(),
        },
    }
    return report


if __name__ == "__main__":
    try:
        print(json.dumps(run(), indent=2))
    finally:
        try:
            main.engine.dispose()
        except Exception:
            pass
        TEMP_DIR.cleanup()
