# VoxoraAI (ResortVoice AI) Implementation Handoff

Last updated: 2026-12-24

## Stage Summary

- **Stage 1: Repository audit & architecture understanding** — DONE
- **Stage 2: Diagnose production & voice failures** — DONE
- **Stage 3: Fix reliability & API integration** — DONE
- **Stage 4: Optimize response latency & streaming** — DONE
- **Stage 5: Improve frontend, backend & AI** — DONE
- **Stage 6: Security, database & performance review** — DONE
- **Stage 7: Automated tests & bounded real E2E diagnostic** — DONE (full live E2E audio validation **PENDING** until TTS quota resets)
- **Stage 8: GitHub, Render & Vercel deployment** — IN PROGRESS

## Root Causes Found & Fixed

1. **Hung E2E test (`task-159`) root cause**:
   - `google-genai`'s `client.interactions` sub-client had hidden internal retries (`max_retries=1`, `retry_connection_errors=True`, `client.timeout=None`) stacked underneath `call_with_retry()`.
   - Combined with `ThreadPoolExecutor(max_workers=2)` issuing concurrent TTS calls on the same `SyncHttpxClient`, HTTP 429/retry contention stalled the run.
   - **Fixed in**:
     - `shared/gemini_runtime.py`: disabled hidden Interactions SDK retries (`max_retries = 0`, `retry_connection_errors = False`) and added `status`, `retry_after`, `request_id`, and `error_type` to retry/failure logs.
     - `backend/app/services/gemini_service.py`: added explicit `GEMINI_TTS_TIMEOUT_MS` timeout (default `25000 ms`) passed to `client.interactions.create(..., timeout=...)`.
     - `backend/app/main.py`: changed `TTS_MAX_WORKERS` default to `1`, added `future.result(timeout=...)`, raised `TTS_MIN_CHARS` default to `240` (reducing 3–4 TTS requests per turn to 1), and added a per-turn TTS quota circuit-breaker so a `429` stops further TTS calls in that turn.
2. **Model compatibility & quota**:
   - `gemini-helium`: `429 RESOURCE_EXHAUSTED` (20 req/day free tier).
   - `gemini-2.5-flash-lite`: `404 NOT_FOUND` (deprecated for new users).
   - `gemini-3.1-flash-lite`: inline audio timed out (30s); RAG stream spiked to `11,551 ms` TTFT and timed out on a prior run.
   - `gemini-3.8-flash`: inline audio returned `504 DEADLINE_EXCEEDED`.
   - **`gemini-3.5-flash-lite`**: works cleanly for BOTH inline STT (`2,044 ms`) and RAG streaming LLM (`2,047 ms` TTFT, `2,238 ms` total) when `ThinkingConfig(thinking_budget=0)` is omitted (`flash-lite` rejects it with `400 INVALID_ARGUMENT`).
3. **LangGraph intent bug**:
   - Fixed missing grouping parentheses in `classify_intent()` (`r"\bconfirm|bOok|reserve|हाँ|yes|ठीक\b"`).
   - Fixed pricing/policy questions containing `"room"` (e.g. `"Is breakfast included in the room rate?"`) being misclassified as `availability` instead of `faq`.
4. **Database & Security**:
   - Added `pool_pre_ping=True`, `pool_recycle=300`, `pool_size=5`, `max_overflow=10` for PostgreSQL/Neon in `backend/app/database/db.py`.
   - Added `onupdate=datetime.utcnow` to `ConversationSession.updated_at`.
   - Added sliding-window rate limiter (`backend/app/services/rate_limiter.py`) and security headers (`X-Content-Type-Options`, `Referrer-Policy`, `X-Frame-Options`).
5. **Frontend (`frontend/src/main.tsx`, `frontend/src/styles.css`)**:
   - Wired streaming `/api/conversations/audio/stream` and `/api/conversations/message/stream` with an audio playback queue, transcript-first rendering, cancellation, retry button on connection error, fresh session on "New conversation", auto-scroll, Hindi greeting, `100dvh` mobile layout, and `generating`/`speaking` status styles.

## Verified Real Gemini Timings (Bounded Diagnostic Run, 2026-12-23/24)

Settings: `GEMINI_MAX_ATTEMPTS=1`, `GEMINI_REQUEST_TIMEOUT_MS=20000`, `GEMINI_TTS_TIMEOUT_MS=20000`, `TTS_MAX_WORKERS=1`, hard overall timeout `90s`.

- **Single short TTS smoke test** (`gemini-3.8-flash-lite-tts`, `"Hello, welcome to The Palm Grove Resort."`):
  - `HTTP 200 OK` in **`5,737 ms`**, `190,828` base64 bytes.
- **Full streaming voice pipeline test** (`POST /api/conversations/audio/stream`, 158,480-byte WAV):
  - Audio upload: `0 ms`
  - STT (`gemini-3.5-flash-lite` inline): **`2,044 ms`** (`HTTP 200 OK`) — exact transcript: `"What time does breakfast start? And do you have a swimming pool?"`
  - LangGraph: **`36 ms`**
  - LLM first token (`gemini-3.5-flash-lite` SSE stream): **`2,839 ms`** from turn start (`~795 ms` after STT + LangGraph)
  - LLM completion: **`3,088 ms`** from turn start (`~249 ms` stream duration)
  - Per-chunk TTS (prior to raising `TTS_MIN_CHARS` from `18` to `240` and adding quota circuit-breaker):
    - Chunk 0: `HTTP 429 Too Many Requests`, `retry_after=48608`, `1,747 ms`
    - Chunk 1: `HTTP 200 OK`, **`6,859 ms`**, `231,920` WAV bytes
    - Chunk 2: `HTTP 429 Too Many Requests`, `retry_after=48601`, `299 ms`
    - Chunk 3: `HTTP 429 Too Many Requests`, `retry_after=30`, `304 ms`
  - Total E2E turn: **`12,092 ms`** (`1` audio chunk succeeded, `3` failed with `429` quota)
- **Turn 2 follow-up** (`"Is breakfast included in the room rate?"`):
  - `intent=faq` (previously misclassified as `availability`)
  - LangGraph: **`6 ms`**
  - LLM first token: **`6,129 ms`**
  - Total: **`6,195 ms`**
  - Response: `"Yes, breakfast is included in the displayed demonstration room rates."`

## Current Test & Build Status

- Backend/root pytest: **`58 passed, 1 warning`** in `8.68s` (all 56 existing tests preserved + `test_audio_stream_quota_error_circuits_remaining_tts_chunks` + `test_tts_executor_shutdown_does_not_block_on_stuck_future`).
- Frontend unit tests: **`8 pass, 0 fail`** (`166.9 ms`).
- Frontend production build (`tsc -b && vite build`): **PASS** (`195 ms`).
- `git diff --check`: **PASS**.
- Executor shutdown: `_get_tts_executor()` / `_shutdown_tts_executor()` in `backend/app/main.py` calls `shutdown(wait=False, cancel_futures=True)` on lifespan exit so a timed-out TTS `Future` cannot hang shutdown; lazily recreates executor if the app restarts (e.g. across `TestClient` sessions).

## Remaining Work (Stage 8)

1. Verify Render env vars (`GEMINI_TEXT_MODEL=gemini-3.5-flash-lite`, `GEMINI_AUDIO_MODEL=gemini-3.5-flash-lite`, `TTS_MAX_WORKERS=1`, `TTS_MIN_CHARS=240`) and Vercel `VITE_API_URL`.
2. **Full live E2E validation: PENDING** — do not repeatedly call Gemini TTS while the free-tier quota (`retry_after=48608s`) is exhausted. Re-run the single-call E2E voice stream test once quota resets (or with a billed key) to confirm actual audio generation and streaming complete with zero `429` errors.
