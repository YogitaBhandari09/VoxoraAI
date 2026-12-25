"""Offline local benchmark for VoxoraAI text/voice streaming paths.

Uses FastAPI TestClient and mocked Gemini services only. No real Gemini API calls.
Run:
    .\\.venv\\Scripts\\python.exe scripts\\benchmark_local.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from backend.app import main


class FakeGemini:
    def configured(self):
        return True

    def generate(self, prompt: str) -> str:
        time.sleep(0.01)
        return "The pool is open from 6 AM to 8 PM daily."

    def generate_stream(self, prompt: str):
        # Simulate tokenized streaming without network.
        for chunk in [
            "The pool is open ",
            "from 6 AM to 8 PM ",
            "daily. Towels are available nearby.",
        ]:
            time.sleep(0.005)
            yield chunk

    def transcribe(self, audio: bytes, mime_type: str, context: str) -> str:
        time.sleep(0.02)
        return "What time is the pool open?"

    def synthesize(self, text: str) -> bytes | None:
        time.sleep(0.01)
        return b"RIFF" + b"\x00" * 64


def valid_webm() -> bytes:
    return b"\x1aE\xdf\xa3" + bytes(96)


@dataclass
class Run:
    total_ms: float
    first_event_ms: float
    event_count: int


def measure_text_stream(client: TestClient, session_id: str, message: str) -> Run:
    started = time.perf_counter()
    first = None
    count = 0
    with client.stream(
        "POST",
        "/api/conversations/message/stream",
        json={"session_id": session_id, "message": message, "language": "en", "voice_mode": False},
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            count += 1
            if first is None:
                first = (time.perf_counter() - started) * 1000
            json.loads(line)
    return Run((time.perf_counter() - started) * 1000, first or 0.0, count)


def measure_audio_stream(client: TestClient, session_id: str) -> Run:
    started = time.perf_counter()
    first = None
    count = 0
    with client.stream(
        "POST",
        "/api/conversations/audio/stream",
        data={"session_id": session_id, "language": "en", "voice_mode": "false"},
        files={"audio": ("recording.webm", valid_webm(), "audio/webm")},
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            count += 1
            if first is None:
                first = (time.perf_counter() - started) * 1000
            json.loads(line)
    return Run((time.perf_counter() - started) * 1000, first or 0.0, count)


def summarize(name: str, runs: list[Run]) -> None:
    print(f"\n{name}")
    print(f"  runs: {len(runs)}")
    print(f"  total_ms:      mean={statistics.mean(r.total_ms for r in runs):.1f} p95={sorted(r.total_ms for r in runs)[max(0, int(len(runs)*0.95)-1)]:.1f}")
    print(f"  first_event_ms: mean={statistics.mean(r.first_event_ms for r in runs):.1f} min={min(r.first_event_ms for r in runs):.1f}")
    print(f"  events:         mean={statistics.mean(r.event_count for r in runs):.1f}")


def main_benchmark() -> None:
    main.gemini_service = FakeGemini()
    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        start.raise_for_status()
        session_id = start.json()["session_id"]

        # Warmup (imports/graph/init paths)
        measure_text_stream(client, session_id, "hello")
        measure_audio_stream(client, session_id)

        text_runs = [measure_text_stream(client, session_id, "What time is the pool open?") for _ in range(7)]
        audio_runs = [measure_audio_stream(client, session_id) for _ in range(5)]
        greeting_runs = [measure_text_stream(client, session_id, "hello") for _ in range(5)]

    summarize("Text FAQ stream (mocked Gemini, no TTS)", text_runs)
    summarize("Greeting stream (no LLM, no RAG)", greeting_runs)
    summarize("Audio stream (mocked STT+LLM, no TTS)", audio_runs)
    print("\nNOTE: This measures local app/orchestration overhead only. Real Gemini/Render network latency dominates production.")


if __name__ == "__main__":
    main_benchmark()
