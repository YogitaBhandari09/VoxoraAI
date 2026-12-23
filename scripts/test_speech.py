#!/usr/bin/env python
"""Run real Gemini speech-to-text and/or text-to-speech integration checks."""

import argparse
import mimetypes
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import (
    GEMINI_API_KEY,
    GEMINI_AUDIO_MODEL,
    GEMINI_TTS_MODEL,
)
from backend.app.services.audio_validation import validate_audio
from backend.app.services.gemini_service import GeminiService


def _http_status(error: Exception) -> int | None:
    status = getattr(error, "code", None)
    if isinstance(status, int):
        return status
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _safe_error(error: Exception) -> str:
    text = str(error)
    if GEMINI_API_KEY:
        text = text.replace(GEMINI_API_KEY, "[REDACTED]")
    text = re.sub(r"(?i)(key|token|authorization)\s*[:=]\s*\S+", r"\1=[REDACTED]", text)
    text = re.sub(r"https?://\S+", "[URL REDACTED]", text)
    return text[:500]


def _audio_mime(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    return mime_type or ""


def _stt(service: GeminiService, audio_path: Path, language: str) -> bool:
    if not audio_path.is_file():
        print(f"STT FAIL: Audio file does not exist: {audio_path}")
        return False
    content = audio_path.read_bytes()
    mime_type = _audio_mime(audio_path)
    try:
        validate_audio(content, mime_type)
    except ValueError as error:
        print(f"STT FAIL: Audio validation: {error}")
        return False
    print(f"STT model: {GEMINI_AUDIO_MODEL}; language: {language}; bytes: {len(content)}")
    started = time.perf_counter()
    try:
        transcript = service.transcribe(
            content,
            mime_type,
            f"Transcribe this guest recording in {language}.",
        )
    except Exception as error:
        elapsed = time.perf_counter() - started
        print(f"STT FAIL after {elapsed:.2f}s: {type(error).__name__}")
        if _http_status(error) is not None:
            print(f"HTTP status: {_http_status(error)}")
        diagnostic = _safe_error(error)
        if diagnostic:
            print(f"Diagnostic: {diagnostic}")
        return False
    elapsed = time.perf_counter() - started
    if not transcript.strip():
        print(f"STT FAIL: Empty transcript after {elapsed:.2f}s.")
        return False
    print(f"STT PASS in {elapsed:.2f}s. Transcript: {transcript}")
    return True


def _tts(service: GeminiService, output_path: Path) -> bool:
    sentence = "Welcome to The Palm Grove Resort. How may I assist you today?"
    print(f"TTS model: {GEMINI_TTS_MODEL}")
    started = time.perf_counter()
    try:
        audio = service.synthesize(sentence)
    except Exception as error:
        elapsed = time.perf_counter() - started
        print(f"TTS FAIL after {elapsed:.2f}s: {type(error).__name__}")
        if _http_status(error) is not None:
            print(f"HTTP status: {_http_status(error)}")
        diagnostic = _safe_error(error)
        if diagnostic:
            print(f"Diagnostic: {diagnostic}")
        return False
    elapsed = time.perf_counter() - started
    if not audio:
        print(f"TTS FAIL: Provider returned no audio after {elapsed:.2f}s.")
        return False
    if not (audio.startswith(b"RIFF") and audio[8:12] == b"WAVE"):
        print(f"TTS FAIL: Expected WAV data; received {len(audio)} bytes with an invalid WAV header.")
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(audio)
    if output_path.stat().st_size == 0:
        print("TTS FAIL: Saved audio file is empty.")
        return False
    print(f"TTS PASS in {elapsed:.2f}s. WAV bytes: {len(audio)}. Saved: {output_path}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, help="Local WAV, WebM, MP3, M4A, or OGG sample for a real STT request.")
    parser.add_argument("--language", choices=("English", "Hindi"), default="English")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "gemini_tts_smoke.wav",
        help="Path for locally saved TTS WAV output.",
    )
    parser.add_argument(
        "--skip-tts",
        action="store_true",
        help="Skip speech generation and only run the supplied STT sample.",
    )
    args = parser.parse_args()

    print(f"Gemini API key configured: {'yes' if GEMINI_API_KEY else 'no'}")
    if not GEMINI_API_KEY:
        print("FAIL: GEMINI_API_KEY is missing from the application environment.")
        return 1
    service = GeminiService()
    passed = True if args.skip_tts else _tts(service, args.output)
    if args.audio:
        passed = _stt(service, args.audio, args.language) and passed
    else:
        print("STT NOT RUN: no sample supplied. Use --audio <path> --language English|Hindi.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
