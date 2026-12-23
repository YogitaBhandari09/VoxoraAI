
import base64
import logging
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
)
from backend.app.services.audio_validation import validate_audio
from backend.app.agent.prompts import RECEPTIONIST_PROMPT
from shared.gemini_runtime import call_with_retry, create_gemini_client


class GeminiService:
    def __init__(self):
        self.client = (
            create_gemini_client(GEMINI_API_KEY, api_version="v1beta")
            if GEMINI_API_KEY
            else None
        )

    def configured(self) -> bool:
        return self.client is not None

    def generate(self, prompt: str) -> str:
        client = self.client
        if client is None:
            raise RuntimeError("Gemini API key is missing.")

        response = call_with_retry(
            lambda: client.models.generate_content(
                model=GEMINI_TEXT_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=RECEPTIONIST_PROMPT,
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

    def generate_stream(self, prompt: str) -> Iterator[str]:
        client = self.client
        if client is None:
            raise RuntimeError("Gemini API key is missing.")

        stream = call_with_retry(
            lambda: client.models.generate_content_stream(
                model=GEMINI_TEXT_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=RECEPTIONIST_PROMPT,
                    temperature=0.3,
                    top_p=0.85,
                    top_k=40,
                    max_output_tokens=180,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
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
            ),
            "text_to_speech",
        )

        output_audio = getattr(interaction, "output_audio", None)
        if output_audio is not None:
            data = getattr(output_audio, "data", None)
            if data:
                return base64.b64decode(data)

        return None
