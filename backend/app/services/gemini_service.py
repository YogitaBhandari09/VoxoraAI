
import base64
import logging
import os
import tempfile
import time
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
from shared.gemini_runtime import (
    call_stream_with_retry,
    call_with_retry,
    create_gemini_client,
)


LOGGER = logging.getLogger(__name__)

DEFAULT_TTS_TIMEOUT_MS = 45_000
MIN_TTS_TIMEOUT_SECONDS = 45.0

GEMINI_AUDIO_MIME_TYPES = {
    "audio/mp4": "audio/m4a",
}


def is_helium_model(model_name: str) -> bool:
    return model_name.strip().lower().startswith("gemini-helium")


def get_tts_timeout_seconds() -> float:
    configured_ms = int(
        os.getenv(
            "GEMINI_TTS_TIMEOUT_MS",
            str(DEFAULT_TTS_TIMEOUT_MS),
        )
    )
    return max(MIN_TTS_TIMEOUT_SECONDS, configured_ms / 1000.0)


class GeminiService:
    def __init__(self):
        self.client = (
            create_gemini_client(
                GEMINI_API_KEY,
                api_version="v1beta",
            )
            if GEMINI_API_KEY
            else None
        )

    def configured(self) -> bool:
        return self.client is not None

    def _text_config(self) -> types.GenerateContentConfig:
        model_name = GEMINI_TEXT_MODEL.lower()

        kwargs = {
            "system_instruction": RECEPTIONIST_PROMPT,
            "max_output_tokens": 180,
        }

        if is_helium_model(model_name):
            # Helium supports MINIMAL and rejects thinking_budget.
            # Sampling parameters are ignored by Helium, so omit them.
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level="MINIMAL"
            )
        else:
            kwargs.update({
                "temperature": 0.3,
                "top_p": 0.85,
                "top_k": 40,
            })

            # Preserve the existing configuration for older models.
            if "flash-lite" not in model_name:
                kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_budget=0
                )

        return types.GenerateContentConfig(**kwargs)

    def _transcription_config(self) -> types.GenerateContentConfig:
        kwargs = {
            "max_output_tokens": 160,
        }

        if is_helium_model(GEMINI_AUDIO_MODEL):
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level="MINIMAL"
            )
        else:
            kwargs["temperature"] = 0.0

        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _extract_response_text(response) -> str:
        """Extract text safely from a GenerateContent response."""
        try:
            direct_text = getattr(response, "text", None)
        except Exception as error:
            LOGGER.warning(
                "Gemini response text accessor failed error_type=%s",
                type(error).__name__,
            )
            direct_text = None

        if direct_text:
            return str(direct_text).strip()

        # Fallback to candidate parts if the convenience text property
        # does not contain the generated response.
        text_parts = []

        for candidate in getattr(response, "candidates", None) or []:
            content = getattr(candidate, "content", None)

            for part in getattr(content, "parts", None) or []:
                part_text = getattr(part, "text", None)
                if part_text:
                    text_parts.append(str(part_text))

        return "\n".join(text_parts).strip()

    @staticmethod
    def _empty_response_details(response) -> str:
        """Return safe response metadata without logging user audio or text."""
        finish_reasons = []

        for candidate in getattr(response, "candidates", None) or []:
            reason = getattr(candidate, "finish_reason", None)
            if reason is not None:
                finish_reasons.append(str(reason))

        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = (
            getattr(prompt_feedback, "block_reason", None)
            if prompt_feedback is not None
            else None
        )

        return (
            f"finish_reasons={finish_reasons or ['unknown']}, "
            f"block_reason={block_reason or 'none'}"
        )

    def generate(self, prompt: str) -> str:
        client = self.client

        if client is None:
            raise RuntimeError("Gemini API key is missing.")

        started = time.perf_counter()
        response = call_with_retry(
            lambda: client.models.generate_content(
                model=GEMINI_TEXT_MODEL,
                contents=prompt,
                config=self._text_config(),
            ),
            "text_generation",
        )
        text = (getattr(response, "text", "") or "").strip()
        LOGGER.info(
            "timing stage=gemini_text_generate outcome=success duration_ms=%d chars=%d",
            round((time.perf_counter() - started) * 1000),
            len(text),
        )
        return text

    def generate_stream(self, prompt: str) -> Iterator[str]:
        client = self.client

        if client is None:
            raise RuntimeError("Gemini API key is missing.")

        def open_stream() -> Iterator[str]:
            started = time.perf_counter()
            first = True
            sdk_stream = client.models.generate_content_stream(
                model=GEMINI_TEXT_MODEL,
                contents=prompt,
                config=self._text_config(),
            )
            try:
                for chunk in sdk_stream:
                    text = getattr(chunk, "text", "") or ""
                    if text:
                        if first:
                            LOGGER.info(
                                "timing stage=gemini_text_first_token duration_ms=%d",
                                round((time.perf_counter() - started) * 1000),
                            )
                            first = False
                        yield text
            finally:
                close = getattr(sdk_stream, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                LOGGER.info(
                    "timing stage=gemini_text_stream_complete duration_ms=%d",
                    round((time.perf_counter() - started) * 1000),
                )

        yield from call_stream_with_retry(
            open_stream,
            "text_generation_stream",
            retry_timeouts=False,
        )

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

        normalized_mime_type = (
            mime_type.split(";", 1)[0].strip().lower()
        )
        normalized_mime_type = GEMINI_AUDIO_MIME_TYPES.get(
            normalized_mime_type,
            normalized_mime_type,
        )

        LOGGER.info(
            "Audio transcription started model=%s mime_type=%s audio_bytes=%d",
            GEMINI_AUDIO_MODEL,
            normalized_mime_type,
            len(audio),
        )

        # Inline audio: one Gemini request, avoiding an unnecessary
        # file upload and a second API interaction.
        if (
            len(audio) <= INLINE_AUDIO_MAX_BYTES
            and hasattr(client, "models")
        ):
            prompt = (
                "Transcribe only the guest request. "
                "Return plain text in the original language. "
                "Do not answer the guest. "
                + context
            )

            started = time.perf_counter()

            response = call_with_retry(
                lambda: client.models.generate_content(
                    model=GEMINI_AUDIO_MODEL,
                    contents=[
                        prompt,
                        types.Part.from_bytes(
                            data=audio,
                            mime_type=normalized_mime_type,
                        ),
                    ],
                    config=self._transcription_config(),
                ),
                "audio_transcription",
                retry_timeouts=False,
            )

            transcript = self._extract_response_text(response)

            duration_ms = round(
                (time.perf_counter() - started) * 1000
            )

            if not transcript:
                details = self._empty_response_details(response)

                LOGGER.warning(
                    "Gemini returned empty transcription "
                    "path=inline model=%s %s duration_ms=%d",
                    GEMINI_AUDIO_MODEL,
                    details,
                    duration_ms,
                )

                raise RuntimeError(
                    "Gemini returned an empty transcript from "
                    f"inline audio transcription ({details})."
                )

            LOGGER.info(
                "timing stage=gemini_audio_transcription "
                "path=inline duration_ms=%d transcript_chars=%d",
                duration_ms,
                len(transcript),
            )

            return transcript

        # Larger audio: use the existing Gemini file-upload route.
        return self._transcribe_via_upload(
            audio,
            normalized_mime_type,
            suffix,
            context,
        )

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

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temp_file:
            temp_file.write(audio)
            temp_path = Path(temp_file.name)

        try:
            upload_started = time.perf_counter()

            uploaded_file = client.files.upload(
                file=str(temp_path),
                config={"mime_type": normalized_mime_type},
            )

            upload_duration_ms = round(
                (time.perf_counter() - upload_started) * 1000
            )

            LOGGER.info(
                "timing stage=gemini_audio_upload duration_ms=%d",
                upload_duration_ms,
            )

            prompt = (
                "Transcribe only the guest request. "
                "Return plain text in the original language. "
                "Do not answer the guest. "
                + context
            )

            transcription_started = time.perf_counter()

            response = call_with_retry(
                lambda: client.models.generate_content(
                    model=GEMINI_AUDIO_MODEL,
                    contents=[
                        prompt,
                        types.Part.from_uri(
                            file_uri=uploaded_file.uri,
                            mime_type=(
                                uploaded_file.mime_type
                                or normalized_mime_type
                            ),
                        ),
                    ],
                    config=self._transcription_config(),
                ),
                "audio_transcription",
                retry_timeouts=False,
            )

            duration_ms = round(
                (time.perf_counter() - transcription_started) * 1000
            )

            transcript = self._extract_response_text(response)

            if not transcript:
                details = self._empty_response_details(response)

                LOGGER.warning(
                    "Gemini returned empty transcription "
                    "path=uploaded_file model=%s %s duration_ms=%d",
                    GEMINI_AUDIO_MODEL,
                    details,
                    duration_ms,
                )

                raise RuntimeError(
                    "Gemini returned an empty transcript from "
                    f"uploaded-file audio transcription ({details})."
                )

            LOGGER.info(
                "timing stage=gemini_audio_transcription "
                "path=uploaded_file duration_ms=%d transcript_chars=%d",
                duration_ms,
                len(transcript),
            )

            return transcript

        finally:
            temp_path.unlink(missing_ok=True)

            if uploaded_file is not None:
                uploaded_name = getattr(
                    uploaded_file,
                    "name",
                    None,
                )

                if uploaded_name:
                    try:
                        client.files.delete(name=uploaded_name)
                    except Exception as error:
                        LOGGER.warning(
                            "Gemini audio cleanup failed error_type=%s",
                            type(error).__name__,
                        )
                else:
                    LOGGER.warning(
                        "Gemini audio cleanup skipped "
                        "reason=missing_file_name"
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
                response_format={
                    "type": "audio",
                },
                generation_config={
                    "speech_config": [
                        {
                            "voice": GEMINI_TTS_VOICE,
                        }
                    ]
                },
                timeout=tts_timeout_seconds,
            ),
            "text_to_speech",
            retry_timeouts=False,
        )

        output_audio = getattr(
            interaction,
            "output_audio",
            None,
        )

        if output_audio is not None:
            data = getattr(output_audio, "data", None)

            if data:
                return base64.b64decode(data)

        LOGGER.warning(
            "Gemini TTS returned no audio model=%s",
            GEMINI_TTS_MODEL,
        )

        return None
