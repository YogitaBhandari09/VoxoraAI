import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[3]
load_dotenv(BASE_DIR / ".env")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'resortvoice.db'}")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite")
GEMINI_AUDIO_MODEL = os.getenv("GEMINI_AUDIO_MODEL", "gemini-3.5-flash-lite")
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Kore")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")
ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
RAG_USE_SEMANTIC = os.getenv("RAG_USE_SEMANTIC", "false").lower() == "true"
RAG_TOP_K = max(1, min(int(os.getenv("RAG_TOP_K", "3")), 8))
INLINE_AUDIO_MAX_BYTES = max(
    256 * 1024,
    int(os.getenv("INLINE_AUDIO_MAX_BYTES", str(4 * 1024 * 1024))),
)
RATE_LIMIT_PER_MINUTE = max(10, int(os.getenv("RATE_LIMIT_PER_MINUTE", "60")))
AUDIO_RATE_LIMIT_PER_MINUTE = max(5, int(os.getenv("AUDIO_RATE_LIMIT_PER_MINUTE", "20")))
MAX_GUEST_MESSAGES_PER_SESSION = max(1, min(int(os.getenv("MAX_GUEST_MESSAGES_PER_SESSION", "10")), 50))


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(value, maximum))


# Gemini Live Interactions feature flag. It stays opt-in until the operator has
# verified the model is enabled for their Google AI Studio / Vertex project.
LIVE_VOICE_ENABLED = _env_bool("LIVE_VOICE_ENABLED", False)
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-live-1")
GEMINI_LIVE_VOICE = os.getenv("GEMINI_LIVE_VOICE", "Kore")
GEMINI_LIVE_THINKING_LEVEL = os.getenv("GEMINI_LIVE_THINKING_LEVEL", "minimal")


@dataclass(frozen=True)
class LiveSettings:
    enabled: bool
    model: str
    voice: str
    thinking_level: str
    api_key: str
    token_ttl_seconds: int
    max_call_seconds: int
    max_active_calls: int
    max_tool_calls: int
    max_transcript_entries: int
    max_reconnects: int
    confirmation_ttl_seconds: int
    history_limit: int
    request_timeout_seconds: float


def get_live_settings() -> LiveSettings:
    """Read live voice settings at request time so the flag is easy to toggle.

    The values mirror the constants above, while allowing tests and operators
    to flip the feature flag without re-importing the whole application.
    """

    language_history_limit = _env_int("LIVE_HISTORY_MESSAGES", 10, 0, 30)
    return LiveSettings(
        enabled=_env_bool("LIVE_VOICE_ENABLED", LIVE_VOICE_ENABLED),
        model=(os.getenv("GEMINI_LIVE_MODEL") or GEMINI_LIVE_MODEL).strip(),
        voice=(os.getenv("GEMINI_LIVE_VOICE") or GEMINI_LIVE_VOICE).strip(),
        thinking_level=(
            os.getenv("GEMINI_LIVE_THINKING_LEVEL") or GEMINI_LIVE_THINKING_LEVEL
        ).strip(),
        api_key=(os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY).strip(),
        token_ttl_seconds=_env_int("LIVE_TOKEN_TTL_SECONDS", 1800, 60, 20 * 3600),
        max_call_seconds=_env_int("LIVE_MAX_CALL_SECONDS", 3600, 60, 24 * 3600),
        max_active_calls=_env_int("LIVE_MAX_ACTIVE_CALLS", 20, 1, 500),
        max_tool_calls=_env_int("LIVE_MAX_TOOL_CALLS", 80, 1, 500),
        max_transcript_entries=_env_int("LIVE_MAX_TRANSCRIPT_ENTRIES", 400, 10, 2000),
        max_reconnects=_env_int("LIVE_MAX_RECONNECTS", 20, 0, 200),
        confirmation_ttl_seconds=_env_int("LIVE_CONFIRMATION_TTL_SECONDS", 300, 30, 1800),
        history_limit=language_history_limit,
        request_timeout_seconds=float(
            _env_int("LIVE_REQUEST_TIMEOUT_SECONDS", 20, 5, 60)
        ),
    )
