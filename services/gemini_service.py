import json
import tempfile
from pathlib import Path
from typing import Any

from google.genai import types

from config import GEMINI_API_KEY, GEMINI_AUDIO_MODEL, GEMINI_TEXT_MODEL
from backend.app.services.audio_validation import validate_audio
from services.performance import run_timed_stage
from shared.gemini_runtime import call_with_retry, create_gemini_client


class GeminiService:
    def __init__(self, api_key: str = GEMINI_API_KEY):
        self.api_key = api_key
        self.client = (
            create_gemini_client(api_key)
            if api_key
            else None
        )

    def is_configured(self) -> bool:
        return self.client is not None

    def generate_text(
        self,
        prompt: str,
        model: str = GEMINI_TEXT_MODEL,
        turn_id: str | None = None,
    ) -> str:
        if not self.is_configured():
            raise RuntimeError("Gemini API key is missing.")

        def generate() -> str:
            response = call_with_retry(
                lambda: self.client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                        top_p=0.85,
                        top_k=40,
                        max_output_tokens=180,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    ),
                ),
                "text_generation",
            )
            return (getattr(response, "text", "") or "").strip()

        return run_timed_stage("text_generation", generate, turn_id, max_attempts=1)

    def transcribe_and_extract(
        self,
        wav_bytes: bytes,
        hotel_profile: dict[str, Any],
        context: list[dict[str, str]],
        turn_id: str | None = None,
    ) -> dict[str, Any]:
        if not self.is_configured():
            raise RuntimeError("Gemini API key is missing.")
        validate_audio(wav_bytes, "audio/wav")

        def transcribe() -> dict[str, Any]:
            temp_path = None
            uploaded_file = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                    temp_file.write(wav_bytes)
                    temp_path = Path(temp_file.name)

                uploaded_file = call_with_retry(
                    lambda: self.client.files.upload(
                        file=str(temp_path),
                        config={"mime_type": "audio/wav"},
                    ),
                    "audio_upload",
                )
                context_text = json.dumps(context[-10:], ensure_ascii=False)
                prompt = (
                    "You are transcribing a guest's spoken request to a hotel receptionist. "
                    "Return valid JSON only with keys: transcript, language, intent, details, confidence. "
                    "Details may contain guest_name, contact_number, email, check_in, check_out, "
                    "adult_count, child_count, room_type, and special_requests. "
                    "Use null for unknown values. Intent should be one of: greeting, faq, availability, "
                    "booking, booking_confirmation, human_help, or other. "
                    f"Hotel context: {json.dumps(hotel_profile, ensure_ascii=False)}\n"
                    f"Recent conversation: {context_text}"
                )
                try:
                    interaction = call_with_retry(
                        lambda: self.client.interactions.create(
                            model=GEMINI_AUDIO_MODEL,
                            input=[
                                {"type": "text", "text": prompt},
                                {
                                    "type": "audio",
                                    "uri": uploaded_file.uri,
                                    "mime_type": uploaded_file.mime_type,
                                },
                            ],
                        ),
                        "audio_transcription",
                    )
                    raw = (interaction.output_text or "").strip()
                except AttributeError:
                    response = call_with_retry(
                        lambda: self.client.models.generate_content(
                            model=GEMINI_AUDIO_MODEL,
                            contents=[
                                prompt,
                                {"mime_type": "audio/wav", "data": wav_bytes},
                            ],
                        ),
                        "audio_transcription",
                    )
                    raw = (getattr(response, "text", "") or "").strip()
                return self._parse_json(raw)
            finally:
                if uploaded_file is not None:
                    try:
                        self.client.files.delete(name=uploaded_file.name)
                    except Exception:
                        pass
                if temp_path is not None:
                    try:
                        temp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

        return run_timed_stage("audio_transcription", transcribe, turn_id, max_attempts=1)

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            lines = [line for line in lines if not line.strip().startswith("```")]
            cleaned = "\n".join(lines)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return {
                "transcript": "",
                "language": "unknown",
                "intent": "other",
                "details": {},
                "confidence": 0,
                "raw": raw,
            }
        if not isinstance(parsed, dict):
            return {
                "transcript": "",
                "language": "unknown",
                "intent": "other",
                "details": {},
                "confidence": 0,
            }
        parsed.setdefault("transcript", "")
        parsed.setdefault("language", "unknown")
        parsed.setdefault("intent", "other")
        parsed.setdefault("details", {})
        parsed.setdefault("confidence", 0)
        return parsed
