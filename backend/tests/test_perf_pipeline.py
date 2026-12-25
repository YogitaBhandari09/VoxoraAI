import json
import time

from fastapi.testclient import TestClient

from backend.app import main


def valid_webm() -> bytes:
    return b"\x1aE\xdf\xa3" + bytes(96)


class FakeGemini:
    def __init__(self):
        self.calls = {"transcribe": 0, "generate_stream": 0, "synthesize": 0}

    def configured(self):
        return True

    def transcribe(self, audio, mime_type, context):
        self.calls["transcribe"] += 1
        return "What time is breakfast?"

    def generate_stream(self, prompt):
        self.calls["generate_stream"] += 1
        assert "Guest message:" in prompt
        yield "Breakfast is served "
        yield "from 7:30 AM to 10:30 AM."

    def synthesize(self, text):
        self.calls["synthesize"] += 1
        return b"RIFFfakewav"


def test_text_stream_first_event_is_fast_and_single_llm_call(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]
        started = time.perf_counter()
        with client.stream(
            "POST",
            "/api/conversations/message/stream",
            json={"session_id": session_id, "message": "What time is breakfast?", "language": "en", "voice_mode": False},
        ) as response:
            assert response.status_code == 200
            first = None
            events = []
            for line in response.iter_lines():
                if not line:
                    continue
                if first is None:
                    first = (time.perf_counter() - started) * 1000
                events.append(json.loads(line))

    assert first is not None and first < 1500
    assert events[-1]["type"] == "done"
    assert fake.calls["generate_stream"] == 1
    assert any(e.get("type") == "text" for e in events)


def test_audio_stream_single_transcription_and_single_generation(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]
        response = client.post(
            "/api/conversations/audio/stream",
            data={"session_id": session_id, "language": "en", "voice_mode": "false"},
            files={"audio": ("recording.webm", valid_webm(), "audio/webm")},
        )

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert events[0]["type"] == "transcript"
    assert events[-1]["type"] == "done"
    assert fake.calls["transcribe"] == 1
    assert fake.calls["generate_stream"] == 1


def test_greeting_uses_no_llm_call(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]
        with client.stream(
            "POST",
            "/api/conversations/message/stream",
            json={"session_id": session_id, "message": "hello", "language": "en", "voice_mode": False},
        ) as response:
            events = [json.loads(line) for line in response.iter_lines() if line]

    assert any(e.get("type") == "text" for e in events)
    assert events[-1]["type"] == "done"
    assert fake.calls["generate_stream"] == 0

def test_conversation_limit_counts_guest_messages_and_hands_off_without_llm(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    monkeypatch.setattr("backend.app.agent.graph.MAX_GUEST_MESSAGES_PER_SESSION", 2)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]

        # 1st guest message is within limit (greeting path, no LLM)
        r = client.post(
            "/api/conversations/message/stream",
            json={"session_id": session_id, "message": "hello", "language": "en", "voice_mode": False},
        )
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        assert events[-1]["type"] == "done"
        assert not any("front desk" in e.get("text", "").lower() for e in events if e.get("type") == "text")

        # 2nd guest message reaches limit -> deterministic handoff, no Gemini generation
        r = client.post(
            "/api/conversations/message/stream",
            json={"session_id": session_id, "message": "What about rooms?", "language": "en", "voice_mode": False},
        )
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        assert any("front desk" in e.get("text", "").lower() for e in events if e.get("type") == "text")
        assert events[-1]["type"] == "done"

        # 3rd guest message is after limit -> handoff again, still no Gemini generation
        r = client.post(
            "/api/conversations/message/stream",
            json={"session_id": session_id, "message": "And one more thing?", "language": "en", "voice_mode": False},
        )
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        assert any("front desk" in e.get("text", "").lower() for e in events if e.get("type") == "text")
        assert events[-1]["type"] == "done"

    assert fake.calls["generate_stream"] == 0
    assert fake.calls["transcribe"] == 0


def test_handoff_applies_to_voice_stream_without_extra_generation(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    monkeypatch.setattr("backend.app.agent.graph.MAX_GUEST_MESSAGES_PER_SESSION", 1)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]
        # first guest message reaches the limit -> handoff
        response = client.post(
            "/api/conversations/audio/stream",
            data={"session_id": session_id, "language": "en", "voice_mode": "false"},
            files={"audio": ("recording.webm", valid_webm(), "audio/webm")},
        )

    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert events[0]["type"] == "transcript"
    assert any("front desk" in e.get("text", "").lower() for e in events if e.get("type") == "text")
    assert events[-1]["type"] == "done"
    assert fake.calls["transcribe"] == 1
    assert fake.calls["generate_stream"] == 0


def test_handoff_preserves_guest_info_and_allows_fresh_conversation(monkeypatch):
    fake = FakeGemini()
    monkeypatch.setattr(main, "gemini_service", fake)
    monkeypatch.setattr("backend.app.agent.graph.MAX_GUEST_MESSAGES_PER_SESSION", 2)

    with TestClient(main.app) as client:
        start = client.post("/api/conversations/start", json={"language": "en"})
        session_id = start.json()["session_id"]
        # 1st guest message (within limit) stores guest info
        r = client.post(
            "/api/conversations/message/stream",
            json={"session_id": session_id, "message": "My name is Yogita and my number is 9999999999", "language": "en", "voice_mode": False},
        )
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        assert events[-1]["type"] == "done"
        assert not any("front desk" in e.get("text", "").lower() for e in events if e.get("type") == "text")

        # 2nd guest message reaches limit -> handoff, no Gemini generation
        r = client.post(
            "/api/conversations/message/stream",
            json={"session_id": session_id, "message": "I need more details", "language": "en", "voice_mode": False},
        )
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        assert any("front desk" in e.get("text", "").lower() for e in events if e.get("type") == "text")
        calls_after_handoff = fake.calls["generate_stream"]

        # 3rd message is after limit -> handoff again, no additional Gemini generation
        r = client.post(
            "/api/conversations/message/stream",
            json={"session_id": session_id, "message": "Another question", "language": "en", "voice_mode": False},
        )
        events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        assert any("front desk" in e.get("text", "").lower() for e in events if e.get("type") == "text")
        assert fake.calls["generate_stream"] == calls_after_handoff

        # session state still has guest info (not deleted)
        state = client.get(f"/api/conversations/{session_id}")
        assert state.status_code == 200
        history = state.json()["history"]
        assert any("Yogita" in m.get("content", "") for m in history if m.get("role") == "user")

        # fresh conversation resets counter
        start2 = client.post("/api/conversations/start", json={"language": "en"})
        assert start2.status_code == 200
        new_session = start2.json()["session_id"]
        assert new_session != session_id
        r2 = client.post(
            "/api/conversations/message/stream",
            json={"session_id": new_session, "message": "hello", "language": "en", "voice_mode": False},
        )
        events2 = [json.loads(line) for line in r2.text.splitlines() if line.strip()]
        assert events2[-1]["type"] == "done"
        assert not any("front desk" in e.get("text", "").lower() for e in events2 if e.get("type") == "text")
