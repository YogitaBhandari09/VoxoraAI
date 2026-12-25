
import base64
import logging
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

from google.genai import types

from backend.app.core.config import (
    GEMINI_API_KEY,
    GEMINI_AUDIO_MODEL,
    GEMINI_TEXT_MODEL,
    GEMINI_TTS_MODEL,
    GEMINI_TTS_VOICE,
    INLINE_AUDIO_MAX_BYTES,
)
from backend.app.services.audio_validation import validate_audio
from backend.app.agent.prompts import RECEPTIONIST_PROMPT
from shared.gemini_runtime import call_with_retry, create_gemini_client


DEFAULT_TTS_TIMEOUT_MS = 45_000
MIN_TTS_TIMEOUT_SECONDS = 45.0
GEMINI_AUDIO_MIME_TYPES = {
    "audio/mp4": "audio/m4a",
}


def get_tts_timeout_seconds() -> float:
    configured_ms = int(
        os.getenv("GEMINI_TTS_TIMEOUT_MS", str(DEFAULT_TTS_TIMEOUT_MS))
    )
    return max(MIN_TTS_TIMEOUT_SECONDS, configured_ms / 1000.0)


class GeminiService:
    def __init__(self):
        self.client = (
            create_gemini_client(GEMINI_API_KEY, api_version="v1beta")
            if GEMINI_API_KEY
            else None
        )

    def configured(self) -> bool:
        return self.client is not None

    def _text_config(self) -> types.GenerateContentConfig:
        kwargs: dict = {
            "system_instruction": RECEPTIONIST_PROMPT,
            "temperature": 0.3,
            "top_p": 0.85,
            "top_k": 40,
            "max_output_tokens": 180,
        }
        # Only set thinking_budget=0 on models that support it; flash-lite models
        # reject it with 400 INVALID_ARGUMENT and are already low-latency.
        if "flash-lite" not in GEMINI_TEXT_MODEL.lower():
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    def generate(self, prompt: str) -> str:
        client = self.client
        if client is None:
            raise RuntimeError("Gemini API key is missing.")

        response = call_with_retry(
            lambda: client.models.generate_content(
                model=GEMINI_TEXT_MODEL,
                contents=prompt,
                config=self._text_config(),
            ),
            "text_generation",
        )

        return (getattr(response, "text", "") or "").strip()

    def generate_stream(self, prompt: str) -> Iterator[str]:
        client = self.client
        if client is None:
            raise RuntimeError("Gemini API key is missing.")

        stream = call_with_retry(
            lambda: client.models.generate_content_stream(
                model=GEMINI_TEXT_MODEL,
                contents=prompt,
                config=self._text_config(),
            ),
            "text_generation_stream",
        )

        for chunk in stream:
            text = getattr(chunk, "text", "") or ""
            if text:
                yield text

    def transcribe(
        self,
        audio: bytes,
        mime_type: str,
        context: str,
    ) -> str:
        client = self.client
        if client is None:
            raise RuntimeError("Gemini API key is missing.")

        suffix = validate_audio(audio, mime_type)
        normalized_mime_type = mime_type.split(";", 1)[0].strip().lower()
        normalized_mime_type = GEMINI_AUDIO_MIME_TYPES.get(
            normalized_mime_type, normalized_mime_type
        )

        if len(audio) <= INLINE_AUDIO_MAX_BYTES and hasattr(client, "models"):
            prompt = (
                "Transcribe only the guest request. "
                "Return plain text, in the original language. "
                + context
            )
            response = call_with_retry(
                lambda: client.models.generate_content(
                    model=GEMINI_AUDIO_MODEL,
                    contents=[
                        prompt,
                        types.Part.from_bytes(data=audio, mime_type=normalized_mime_type),
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=160,
                    ),
                ),
                "audio_transcription",
            )
            transcript = str(getattr(response, "text", "") or "").strip()
            if not transcript:
                raise RuntimeError("Gemini returned an empty transcript.")
            return transcript

        return self._transcribe_via_upload(audio, normalized_mime_type, suffix, context)

    def _transcribe_via_upload(
        self,
        audio: bytes,
        normalized_mime_type: str,
        suffix: str,
        context: str,
    ) -> str:
        client = self.client
        if client is None:
            raise RuntimeError("Gemini API key is missing.")

        uploaded_file = None
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(audio)
            temp_path = Path(temp_file.name)

        try:
            uploaded_file = client.files.upload(
                file=str(temp_path),
                config={"mime_type": normalized_mime_type},
            )
            interaction = call_with_retry(
                lambda: client.interactions.create(
                    model=GEMINI_AUDIO_MODEL,
                    input=[
                        {
                            "type": "text",
                            "text": (
                                "Transcribe only the guest request. "
                                "Return plain text, in the original language. "
                                + context
                            ),
                        },
                        {
                            "type": "audio",
                            "uri": uploaded_file.uri,
                            "mime_type": uploaded_file.mime_type,
                        },
                    ],
                    store=False,
                ),
                "audio_transcription",
            )

            transcript = str(getattr(interaction, "output_text", "") or "").strip()
            if not transcript:
                raise RuntimeError("Gemini returned an empty transcript.")
            return transcript
        finally:
            temp_path.unlink(missing_ok=True)
            if uploaded_file is not None:
                uploaded_name = getattr(uploaded_file, "name", None)
                if uploaded_name:
                    try:
                        client.files.delete(name=uploaded_name)
                    except Exception as error:
                        logging.getLogger(__name__).warning(
                            "Gemini audio cleanup failed error_type=%s",
                            type(error).__name__,
                        )
                else:
                    logging.getLogger(__name__).warning(
                        "Gemini audio cleanup skipped reason=missing_file_name"
                    )

    def synthesize(self, text: str) -> bytes | None:
        client = self.client
        if client is None:
            return None

        tts_timeout_seconds = get_tts_timeout_seconds()

        interaction = call_with_retry(
            lambda: client.interactions.create(
                model=GEMINI_TTS_MODEL,
                input=[
                    {
                        "type": "user_input",
                        "content": [
                            {
                                "type": "text",
                                "text": text,
                                "annotations": [
                                    {
                                        "type": "speech_metadata",
                                        "style": (
                                            "warm, welcoming, calm, "
                                            "and professional"
                                        ),
                                    }
                                ],
                            }
                        ],
                    }
                ],
                response_format={"type": "audio"},
                generation_config={
                    "speech_config": [{"voice": GEMINI_TTS_VOICE}]
                },
                timeout=tts_timeout_seconds,
            ),
            "text_to_speech",
            retry_timeouts=False,
        )

        output_audio = getattr(interaction, "output_audio", None)
        if output_audio is not None:
            data = getattr(output_audio, "data", None)
            if data:
                return base64.b64decode(data)

        return None
