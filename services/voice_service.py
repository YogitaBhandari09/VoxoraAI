import base64

from config import GEMINI_API_KEY, GEMINI_TTS_MODEL, TTS_VOICE
from services.performance import run_timed_stage
from shared.gemini_runtime import call_with_retry, create_gemini_client


class VoiceService:
    def __init__(self, api_key: str = GEMINI_API_KEY):
        self.api_key = api_key
        self.client = (
            create_gemini_client(api_key, api_version="v1beta")
            if api_key
            else None
        )

    def is_configured(self) -> bool:
        return self.client is not None

    def synthesize(
        self,
        text: str,
        model: str = GEMINI_TTS_MODEL,
        voice: str = TTS_VOICE,
        turn_id: str | None = None,
    ) -> bytes | None:
        if not self.is_configured():
            raise RuntimeError("Gemini API key is missing.")
        if not text.strip():
            return None

        def synthesize() -> bytes:
            interaction = call_with_retry(
                lambda: self.client.interactions.create(
                    model=model,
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
                    generation_config={"speech_config": [{"voice": voice}]},
                ),
                "text_to_speech",
            )
            output_audio = getattr(interaction, "output_audio", None)
            if output_audio is not None:
                data = getattr(output_audio, "data", None)
                if data:
                    return base64.b64decode(data)
            for step in getattr(interaction, "steps", []) or []:
                for content in getattr(step, "content", []) or []:
                    data = getattr(content, "data", None)
                    if data:
                        return base64.b64decode(data)
            raise RuntimeError("Gemini TTS returned no playable audio.")

        return run_timed_stage("text_to_speech", synthesize, turn_id, max_attempts=1)
