import base64
import tempfile
from pathlib import Path

from google import genai

from backend.app.core.config import (
    GEMINI_API_KEY,
    GEMINI_AUDIO_MODEL,
    GEMINI_TEXT_MODEL,
    GEMINI_TTS_MODEL,
    GEMINI_TTS_VOICE,
)


class GeminiService:
    def __init__(self):
        self.client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options={"api_version": "v1beta", "retry_options": {"attempts": 1}},
        ) if GEMINI_API_KEY else None

    def configured(self) -> bool:
        return self.client is not None

    def generate(self, prompt: str) -> str:
        if not self.configured():
            raise RuntimeError("Gemini API key is missing.")
        response = self.client.models.generate_content(model=GEMINI_TEXT_MODEL, contents=prompt)
        return (getattr(response, "text", "") or "").strip()

    def transcribe(self, audio: bytes, mime_type: str, context: str) -> str:
        if not self.configured():
            raise RuntimeError("Gemini API key is missing.")
        suffix = ".wav" if "wav" in mime_type else ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp.write(audio)
            temp_path = Path(temp.name)
        uploaded = None
        try:
            uploaded = self.client.files.upload(
                file=str(temp_path),
                config={"mime_type": mime_type},
            )
            interaction = self.client.interactions.create(
                model=GEMINI_AUDIO_MODEL,
                input=[
                    {"type": "text", "text": "Transcribe only the guest request. Return plain text, in the original language. " + context},
                    {"type": "audio", "uri": uploaded.uri, "mime_type": uploaded.mime_type},
                ],
            )
            return (interaction.output_text or "").strip()
        finally:
            if uploaded is not None:
                try:
                    self.client.files.delete(name=uploaded.name)
                except Exception:
                    pass
            temp_path.unlink(missing_ok=True)

    def synthesize(self, text: str) -> bytes | None:
        if not self.configured():
            return None
        interaction = self.client.interactions.create(
            model=GEMINI_TTS_MODEL,
            input=[{
                "type": "user_input",
                "content": [{
                    "type": "text",
                    "text": text,
                    "annotations": [{
                        "type": "speech_metadata",
                        "style": "warm, welcoming, calm, and professional",
                    }],
                }],
            }],
            response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": GEMINI_TTS_VOICE}]},
        )
        if getattr(interaction, "output_audio", None):
            data = getattr(interaction.output_audio, "data", None)
            if data:
                return base64.b64decode(data)
        return None
