import os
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
