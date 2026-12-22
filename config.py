import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
HOTEL_PROFILE_PATH = BASE_DIR / "data" / "hotel_profile.json"
load_dotenv(BASE_DIR / ".env")


def get_secret(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


def load_hotel_profile() -> dict[str, Any]:
    with HOTEL_PROFILE_PATH.open("r", encoding="utf-8") as handle:
        profile = json.load(handle)
    if not isinstance(profile, dict) or "hotel_name" not in profile:
        raise ValueError("The hotel profile is invalid.")
    return profile


GEMINI_API_KEY = get_secret("GEMINI_API_KEY")
GEMINI_AUDIO_MODEL = get_secret("GEMINI_AUDIO_MODEL", "gemini-3.8-flash")
GEMINI_TEXT_MODEL = get_secret("GEMINI_TEXT_MODEL", "gemini-3.8-flash")
GEMINI_TTS_MODEL = get_secret("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
TTS_VOICE = get_secret("GEMINI_TTS_VOICE", "Kore")
