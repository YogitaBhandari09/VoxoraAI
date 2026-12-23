#!/usr/bin/env python
"""Make a real, configured-model Gemini text-generation request."""

import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import importlib.metadata

from backend.app.core.config import GEMINI_API_KEY, GEMINI_TEXT_MODEL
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


def main() -> int:
    print(f"Gemini API key configured: {'yes' if GEMINI_API_KEY else 'no'}")
    print(f"google-genai SDK: {importlib.metadata.version('google-genai')}")
    print(f"Configured text model: {GEMINI_TEXT_MODEL}")
    if not GEMINI_API_KEY:
        print("FAIL: GEMINI_API_KEY is missing from the application environment.")
        return 1

    service = GeminiService()
    started = time.perf_counter()
    try:
        response = service.generate("Reply with exactly GEMINI_OK.")
    except Exception as error:
        elapsed = time.perf_counter() - started
        print(f"FAIL: Gemini generation failed after {elapsed:.2f}s.")
        print(f"Error category: {type(error).__name__}")
        status = _http_status(error)
        if status is not None:
            print(f"HTTP status: {status}")
        safe = _safe_error(error)
        if safe:
            print(f"Diagnostic: {safe}")
        return 1

    elapsed = time.perf_counter() - started
    print(f"PASS: Gemini generation completed in {elapsed:.2f}s.")
    print(f"Actual response: {response}")
    if not response:
        print("FAIL: The configured model returned an empty response.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
