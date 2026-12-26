import base64
import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from contextlib import asynccontextmanager
from collections.abc import Iterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from backend.app.agent.graph import build_graph
from backend.app.api.live import router as live_router
from backend.app.core.config import (
    AUDIO_RATE_LIMIT_PER_MINUTE,
    FRONTEND_URL,
    RATE_LIMIT_PER_MINUTE,
)
from backend.app.database.db import Base, SessionLocal, engine
from backend.app.models import models
from backend.app.schemas.schemas import (
    MessageRequest,
    ReservationCancelRequest,
    ReservationCreateRequest,
    ReservationLookupRequest,
    ReservationModifyRequest,
    StartConversationRequest,
)
from backend.app.services import conversation_state
from backend.app.services.audio_validation import MAX_AUDIO_BYTES, validate_audio
from backend.app.services.gemini_service import GeminiService, get_tts_timeout_seconds
from backend.app.services.rate_limiter import SlidingWindowRateLimiter
from backend.app.services.reservation_service import seed_inventory
from backend.app.services.sentence_splitter import SentenceBuffer
from shared.gemini_runtime import (
    gemini_error_category,
    gemini_error_metadata,
    safe_generation_error_message,
)


LOGGER = logging.getLogger("resortvoice.performance")
gemini_service = GeminiService()
graph = build_graph()
api_rate_limiter = SlidingWindowRateLimiter(RATE_LIMIT_PER_MINUTE, window_seconds=60.0)
audio_rate_limiter = SlidingWindowRateLimiter(AUDIO_RATE_LIMIT_PER_MINUTE, window_seconds=60.0)
TTS_MAX_WORKERS = max(1, min(int(os.getenv("TTS_MAX_WORKERS", "1")), 2))
TTS_FUTURE_TIMEOUT_SECONDS = get_tts_timeout_seconds() + 5.0
_tts_executor_lock = threading.Lock()
_tts_executor: ThreadPoolExecutor | None = None


def _get_tts_executor() -> ThreadPoolExecutor:
    global _tts_executor
    with _tts_executor_lock:
        if _tts_executor is None:
            _tts_executor = ThreadPoolExecutor(
                max_workers=TTS_MAX_WORKERS,
                thread_name_prefix="rv-tts",
            )
        return _tts_executor


def _shutdown_tts_executor() -> None:
    global _tts_executor
    with _tts_executor_lock:
        executor = _tts_executor
        _tts_executor = None
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        seed_inventory(db)
    try:
        yield
    finally:
        _shutdown_tts_executor()


app = FastAPI(
    title="ResortVoice AI",
    version="1.1.0",
    lifespan=lifespan,
)

allowed_origins = list(dict.fromkeys([
    FRONTEND_URL.rstrip("/"),
    "https://voxora-ai-theta.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "X-Call-Token"],
)
app.include_router(live_router)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    if path != "/api/health" and request.method != "OPTIONS":
        client_host = request.client.host if request.client else "unknown"
        forwarded = request.headers.get("x-forwarded-for", "")
        client_ip = forwarded.split(",", 1)[0].strip() if forwarded else client_host

        limiter = audio_rate_limiter if path.startswith("/api/conversations/audio") else api_rate_limiter
        allowed, retry_after = limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Please wait a moment and try again."},
                headers={"Retry-After": str(retry_after)},
            )

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    return response


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "ResortVoice AI",
    }


@app.post("/api/conversations/start")
def start_conversation(payload: StartConversationRequest):
    session_id = str(uuid.uuid4())
    greeting = (
        "नमस्ते! द पाम ग्रोव रिज़ॉर्ट में आपका स्वागत है। मैं आज आपकी कैसे मदद कर सकती हूँ?"
        if payload.language == "hi"
        else "Good afternoon! Welcome to The Palm Grove Resort. How may I assist you today?"
    )

    with SessionLocal() as db:
        db.add(
            models.ConversationSession(
                id=session_id,
                language=payload.language,
                state_json=json.dumps({
                    "guest_information": {},
                    "conversation_history": [],
                }),
            )
        )
        db.commit()

    return {
        "session_id": session_id,
        "response": greeting,
    }


def save_state(session_id: str, result: dict):
    # Uses the shared state lock so concurrent live-call transcript writes
    # cannot interleave with a text turn's state persistence.
    conversation_state.save_state_snapshot(session_id, result)


def _safe_synthesize(
    text: str,
    turn_id: str,
    chunk_index: int,
    quota_flag: dict[str, bool] | None = None,
) -> tuple[bytes | None, int, str | None]:
    if quota_flag and quota_flag.get("tripped"):
        return None, 0, None
    started = time.perf_counter()
    try:
        audio = gemini_service.synthesize(text)
        duration_ms = round((time.perf_counter() - started) * 1000)
        LOGGER.info(
            "timing stage=tts_chunk turn_id=%s index=%d outcome=%s duration_ms=%d",
            turn_id,
            chunk_index,
            "success" if audio else "empty",
            duration_ms,
        )
        if not audio:
            return None, duration_ms, "empty_audio"
        return audio, duration_ms, None
    except Exception as error:
        category = gemini_error_category(error)
        if category == "quota" and quota_flag is not None:
            quota_flag["tripped"] = True
        duration_ms = round((time.perf_counter() - started) * 1000)
        LOGGER.warning(
            "TTS chunk failed turn_id=%s index=%d category=%s duration_ms=%d",
            turn_id,
            chunk_index,
            category,
            duration_ms,
        )
        return None, duration_ms, category


def _format_ndjson(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _drain_ready_audio(
    pending: list[tuple[int, str, Future]],
    *,
    block: bool,
    timings: dict[str, int],
    turn_started: float,
) -> Iterator[str]:
    while pending:
        idx, sentence, future = pending[0]
        if not block and not future.done():
            break
        pending.pop(0)
        try:
            audio_bytes, _chunk_ms, error_category = future.result(
                timeout=TTS_FUTURE_TIMEOUT_SECONDS
            )
        except FuturesTimeoutError:
            LOGGER.warning("TTS chunk future timed out index=%d", idx)
            yield _format_ndjson({
                "type": "audio_error",
                "index": idx,
                "category": "timeout",
                "detail": "Speech generation timed out.",
            })
            continue
        except Exception as error:
            category = gemini_error_category(error)
            LOGGER.warning(
                "TTS chunk future failed index=%d category=%s error_type=%s",
                idx,
                category,
                type(error).__name__,
            )
            yield _format_ndjson({
                "type": "audio_error",
                "index": idx,
                "category": category,
                "detail": "Speech generation is temporarily unavailable.",
            })
            continue
        if audio_bytes:
            if "first_audio_chunk_ms" not in timings:
                timings["first_audio_chunk_ms"] = round((time.perf_counter() - turn_started) * 1000)
            yield _format_ndjson({
                "type": "audio",
                "index": idx,
                "text": sentence,
                "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
                "mime_type": "audio/wav",
            })
        elif error_category:
            if error_category == "quota":
                detail = "Speech generation quota is exhausted."
            elif error_category == "empty_audio":
                detail = "Speech generation returned no audio."
            elif error_category == "timeout":
                detail = "Speech generation timed out."
            elif error_category == "authentication":
                detail = "Speech generation is not configured."
            else:
                detail = "Speech generation is temporarily unavailable."
            yield _format_ndjson({
                "type": "audio_error",
                "index": idx,
                "category": error_category,
                "detail": detail,
            })


def _stream_turn_events(
    *,
    turn_id: str,
    turn_started: float,
    session_id: str,
    result: dict,
    voice_mode: bool,
    timings: dict[str, int],
    transcript: str | None = None,
) -> Iterator[str]:
    base_result = {
        "session_id": session_id,
        "intent": result["current_intent"],
        "booking_status": result.get("booking_status"),
        "availability": result.get("availability_results", []),
    }
    if transcript is not None:
        base_result["transcript"] = transcript

    accumulated: list[str] = []
    prompt = result.get("gemini_prompt")
    # Use a larger sentence chunk threshold by default to minimize TTS API calls
    # (1 request per typical receptionist reply instead of 3-4) and avoid hitting
    # Gemini free-tier RPM/RPD quota limits.
    tts_min_chars = max(18, int(os.getenv("TTS_MIN_CHARS", "240")))
    sentence_buffer = SentenceBuffer(min_chars=tts_min_chars)
    pending_tts: list[tuple[int, str, Future]] = []
    tts_index = 0
    tts_enabled = voice_mode and gemini_service.configured()
    tts_quota_flag = {"tripped": False}
    stream_failed = False

    def cancel_pending_tts() -> None:
        while pending_tts:
            _idx, _s, queued_future = pending_tts.pop(0)
            queued_future.cancel()

    def queue_sentence(sentence: str):
        nonlocal tts_index
        if (
            stream_failed
            or not tts_enabled
            or tts_quota_flag["tripped"]
            or not sentence.strip()
        ):
            return
        future = _get_tts_executor().submit(_safe_synthesize, sentence, turn_id, tts_index, tts_quota_flag)
        pending_tts.append((tts_index, sentence, future))
        tts_index += 1

    def drain_audio(*, block: bool) -> Iterator[str]:
        for event_line in _drain_ready_audio(
            pending_tts,
            block=block,
            timings=timings,
            turn_started=turn_started,
        ):
            if '"category": "quota"' in event_line:
                tts_quota_flag["tripped"] = True
                cancel_pending_tts()
                yield event_line
                break
            yield event_line

    if prompt:
        first_text = True
        stream_started = time.perf_counter()
        try:
            for text in gemini_service.generate_stream(prompt):
                if first_text:
                    timings["first_text_ms"] = round((time.perf_counter() - turn_started) * 1000)
                    LOGGER.info(
                        "timing stage=time_to_first_streamed_text turn_id=%s duration_ms=%d",
                        turn_id,
                        timings["first_text_ms"],
                    )
                    first_text = False

                accumulated.append(text)
                yield _format_ndjson({"type": "text", "text": text})

                if tts_enabled:
                    for sentence in sentence_buffer.push(text):
                        queue_sentence(sentence)
                    yield from drain_audio(block=False)
        except Exception as error:
            stream_failed = True
            category = gemini_error_category(error)
            meta = gemini_error_metadata(error)
            elapsed_ms = round((time.perf_counter() - stream_started) * 1000)
            partial = bool(accumulated)
            LOGGER.warning(
                "Gemini stream failed turn_id=%s category=%s error_type=%s status=%s "
                "retry_after=%s request_id=%s partial=%s duration_ms=%d",
                turn_id,
                category,
                meta["error_type"],
                meta["status"],
                meta["retry_after"],
                meta["request_id"],
                str(partial).lower(),
                elapsed_ms,
            )
            cancel_pending_tts()
            detail = safe_generation_error_message(category, partial=partial)
            if not partial:
                accumulated.append(detail)
            # Never append fallback text after partial output: the user
            # already sees the streamed prefix, so emit an error event only.
            yield _format_ndjson({
                "type": "error",
                "category": category,
                "detail": detail,
                "recoverable": True,
            })
    else:
        final_response = result.get("final_response", "")
        if final_response:
            timings["first_text_ms"] = round((time.perf_counter() - turn_started) * 1000)
            accumulated.append(final_response)
            yield _format_ndjson({"type": "text", "text": final_response})
            if tts_enabled:
                for sentence in sentence_buffer.push(final_response):
                    queue_sentence(sentence)

    if tts_enabled and not stream_failed:
        tail = sentence_buffer.flush()
        if tail:
            queue_sentence(tail)

    response = "".join(accumulated).strip()
    if response:
        result["final_response"] = response
        if prompt:
            result["conversation_history"] = result["conversation_history"] + [
                {"role": "assistant", "content": response}
            ]
        try:
            save_state(session_id, result)
        except Exception as error:
            LOGGER.warning(
                "text_turn_state_save_failed turn_id=%s error_type=%s",
                turn_id,
                type(error).__name__,
            )

    timings["text_complete_ms"] = round((time.perf_counter() - turn_started) * 1000)

    if tts_enabled and pending_tts and not stream_failed:
        yield from drain_audio(block=True)

    timings["total_ms"] = round((time.perf_counter() - turn_started) * 1000)
    LOGGER.info(
        "timing stage=turn_total turn_id=%s outcome=success duration_ms=%d",
        turn_id,
        timings["total_ms"],
    )

    yield _format_ndjson({
        **base_result,
        "type": "done",
        "response": response,
        "timings_ms": timings,
    })


@app.post("/api/conversations/message")
async def send_message(payload: MessageRequest):
    turn_id = uuid.uuid4().hex
    started_at = time.perf_counter()
    LOGGER.info("timing stage=request_received turn_id=%s endpoint=/api/conversations/message", turn_id)
    graph_started = time.perf_counter()

    result = await run_in_threadpool(
        graph.invoke,
        {
            "session_id": payload.session_id,
            "turn_id": turn_id,
            "message": payload.message,
            "language": payload.language,
        },
    )

    LOGGER.info(
        "timing stage=langgraph_execution turn_id=%s outcome=success duration_ms=%d",
        turn_id,
        round((time.perf_counter() - graph_started) * 1000),
    )

    save_started = time.perf_counter()
    save_state(payload.session_id, result)
    LOGGER.info(
        "timing stage=save_state turn_id=%s duration_ms=%d",
        turn_id,
        round((time.perf_counter() - save_started) * 1000),
    )

    LOGGER.info(
        "timing stage=turn_total turn_id=%s outcome=success duration_ms=%d",
        turn_id,
        round((time.perf_counter() - started_at) * 1000),
    )

    return {
        "session_id": payload.session_id,
        "response": result["final_response"],
        "intent": result["current_intent"],
        "booking_status": result.get("booking_status"),
        "availability": result.get("availability_results", []),
        "history": result.get("conversation_history", []),
    }


@app.post("/api/conversations/message/stream")
async def stream_message(payload: MessageRequest):
    turn_id = uuid.uuid4().hex
    turn_started = time.perf_counter()
    timings: dict[str, int] = {}
    LOGGER.info("timing stage=request_received turn_id=%s endpoint=/api/conversations/message/stream", turn_id)

    graph_started = time.perf_counter()
    result = await run_in_threadpool(
        graph.invoke,
        {
            "session_id": payload.session_id,
            "turn_id": turn_id,
            "message": payload.message,
            "language": payload.language,
            "stream_response": True,
        },
    )
    timings["langgraph_ms"] = round((time.perf_counter() - graph_started) * 1000)

    LOGGER.info(
        "timing stage=langgraph_execution turn_id=%s outcome=success duration_ms=%d",
        turn_id,
        timings["langgraph_ms"],
    )

    return StreamingResponse(
        _stream_turn_events(
            turn_id=turn_id,
            turn_started=turn_started,
            session_id=payload.session_id,
            result=result,
            voice_mode=payload.voice_mode,
            timings=timings,
        ),
        media_type="application/x-ndjson",
    )


async def _read_and_validate_audio(audio: UploadFile, turn_id: str) -> tuple[bytes, str, int]:
    upload_started = time.perf_counter()
    content_buffer = bytearray()
    while len(content_buffer) <= MAX_AUDIO_BYTES:
        remaining = MAX_AUDIO_BYTES + 1 - len(content_buffer)
        chunk = await audio.read(min(64 * 1024, remaining))
        if not chunk:
            break
        content_buffer.extend(chunk)
    await audio.close()
    upload_ms = round((time.perf_counter() - upload_started) * 1000)

    if len(content_buffer) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail="The recording exceeds the 8 MB size limit.",
        )

    content = bytes(content_buffer)
    raw_content_type = audio.content_type or ""
    mime_type = raw_content_type.split(";", 1)[0].strip().lower()

    LOGGER.info(
        "timing stage=audio_upload_read turn_id=%s outcome=success duration_ms=%d bytes=%d",
        turn_id,
        upload_ms,
        len(content),
    )

    validate_started = time.perf_counter()
    try:
        validate_audio(content, raw_content_type)
    except ValueError as error:
        message = str(error)
        status_code = (
            413 if "8 MB" in message
            else 415 if "Unsupported" in message
            else 422
        )
        raise HTTPException(status_code=status_code, detail=message) from error
    validation_ms = round((time.perf_counter() - validate_started) * 1000)
    LOGGER.info(
        "timing stage=audio_validation turn_id=%s duration_ms=%d",
        turn_id,
        validation_ms,
    )

    return content, mime_type, upload_ms


async def _transcribe_or_raise(
    content: bytes,
    mime_type: str,
    language: str,
    turn_id: str,
) -> tuple[str, int]:
    transcription_started = time.perf_counter()
    LOGGER.info("timing stage=transcription_start turn_id=%s", turn_id)

    try:
        transcript = await run_in_threadpool(
            gemini_service.transcribe,
            content,
            mime_type,
            "Conversation language: " + language,
        )
    except Exception as error:
        category = gemini_error_category(error)
        reason = "provider_error"
        safe_error_message = ""

        # RuntimeError messages raised by GeminiService are application-generated
        # diagnostics (for example, an empty transcript or a missing API key).
        # Do not log audio bytes, transcript content, request payloads, or secrets.
        if isinstance(error, RuntimeError):
            message = str(error).lower()

            if "empty transcript" in message:
                safe_error_message = "Gemini returned an empty transcript."
                if "inline" in message:
                    reason = "empty_transcript_inline"
                elif "uploaded-file" in message:
                    reason = "empty_transcript_uploaded_file"
                else:
                    reason = "empty_transcript"
            elif "api key is missing" in message:
                reason = "missing_api_key"
                safe_error_message = "Gemini API key is missing."
            else:
                reason = "runtime_error"

        duration_ms = round(
            (time.perf_counter() - transcription_started) * 1000
        )
        LOGGER.warning(
            "Speech transcription failed turn_id=%s category=%s "
            "error_type=%s reason=%s duration_ms=%d error_message=%s",
            turn_id,
            category,
            type(error).__name__,
            reason,
            duration_ms,
            safe_error_message or "[not logged]",
        )

        if reason.startswith("empty_transcript"):
            raise HTTPException(
                status_code=422,
                detail=(
                    "Speech could not be recognized. "
                    "Please speak clearly or continue by text."
                ),
            ) from error

        if reason == "missing_api_key" or category == "authentication":
            raise HTTPException(
                status_code=503,
                detail=(
                    "Speech transcription is not configured. "
                    "Please continue by text."
                ),
            ) from error

        if category == "quota":
            raise HTTPException(
                status_code=429,
                detail=(
                    "Speech transcription quota is exhausted. "
                    "Please continue by text."
                ),
            ) from error

        if category == "timeout":
            raise HTTPException(
                status_code=504,
                detail=(
                    "Speech transcription timed out. "
                    "Please try a shorter recording or continue by text."
                ),
            ) from error

        if category == "temporary_outage":
            raise HTTPException(
                status_code=503,
                detail=(
                    "Speech transcription is temporarily unavailable. "
                    "Please continue by text."
                ),
            ) from error

        raise HTTPException(
            status_code=503,
            detail=(
                "Speech transcription failed. "
                "Please continue by text."
            ),
        ) from error

    transcription_ms = round(
        (time.perf_counter() - transcription_started) * 1000
    )

    if not isinstance(transcript, str) or not transcript.strip():
        LOGGER.warning(
            "Empty transcript after transcription turn_id=%s duration_ms=%d",
            turn_id,
            transcription_ms,
        )
        raise HTTPException(
            status_code=422,
            detail="Could not recognize the recording. Please try again or continue by text.",
        )

    transcript = transcript.strip()
    LOGGER.info(
        "timing stage=speech_transcription turn_id=%s "
        "outcome=success duration_ms=%d transcript_chars=%d",
        turn_id,
        transcription_ms,
        len(transcript),
    )

    return transcript, transcription_ms

@app.post("/api/conversations/audio")
async def send_audio(
    session_id: str = Form(...),
    language: str = Form("en"),
    audio: UploadFile = File(...),
):
    turn_id = uuid.uuid4().hex
    turn_started = time.perf_counter()
    LOGGER.info("timing stage=request_received turn_id=%s endpoint=/api/conversations/audio", turn_id)
    content, mime_type, _upload_ms = await _read_and_validate_audio(audio, turn_id)
    transcript, _transcription_ms = await _transcribe_or_raise(content, mime_type, language, turn_id)

    graph_started = time.perf_counter()
    result = await run_in_threadpool(
        graph.invoke,
        {
            "session_id": session_id,
            "turn_id": turn_id,
            "message": transcript,
            "language": "hi" if language == "hi" else "en",
        },
    )
    LOGGER.info(
        "timing stage=langgraph_execution turn_id=%s outcome=success duration_ms=%d",
        turn_id,
        round((time.perf_counter() - graph_started) * 1000),
    )
    save_started = time.perf_counter()
    save_state(session_id, result)
    LOGGER.info(
        "timing stage=save_state turn_id=%s duration_ms=%d",
        turn_id,
        round((time.perf_counter() - save_started) * 1000),
    )
    LOGGER.info(
        "timing stage=turn_total turn_id=%s outcome=success duration_ms=%d",
        turn_id,
        round((time.perf_counter() - turn_started) * 1000),
    )

    return {
        "session_id": session_id,
        "response": result["final_response"],
        "intent": result["current_intent"],
        "booking_status": result.get("booking_status"),
        "availability": result.get("availability_results", []),
        "history": result.get("conversation_history", []),
        "transcript": transcript,
    }


@app.post("/api/conversations/audio/stream")
async def stream_audio(
    session_id: str = Form(...),
    language: str = Form("en"),
    voice_mode: bool = Form(True),
    audio: UploadFile = File(...),
):
    turn_id = uuid.uuid4().hex
    turn_started = time.perf_counter()
    timings: dict[str, int] = {}
    LOGGER.info("timing stage=request_received turn_id=%s endpoint=/api/conversations/audio/stream", turn_id)

    content, mime_type, upload_ms = await _read_and_validate_audio(audio, turn_id)
    timings["audio_upload_ms"] = upload_ms

    transcript, transcription_ms = await _transcribe_or_raise(content, mime_type, language, turn_id)
    timings["transcription_ms"] = transcription_ms

    normalized_language = "hi" if language == "hi" else "en"
    graph_started = time.perf_counter()
    result = await run_in_threadpool(
        graph.invoke,
        {
            "session_id": session_id,
            "turn_id": turn_id,
            "message": transcript,
            "language": normalized_language,
            "stream_response": True,
        },
    )
    timings["langgraph_ms"] = round((time.perf_counter() - graph_started) * 1000)
    timings["graph_to_transcript_event_ms"] = round((time.perf_counter() - turn_started) * 1000)
    LOGGER.info(
        "timing stage=audio_turn_pre_stream turn_id=%s upload_ms=%d transcription_ms=%d langgraph_ms=%d",
        turn_id,
        timings["audio_upload_ms"],
        timings["transcription_ms"],
        timings["langgraph_ms"],
    )

    def stream_with_transcript() -> Iterator[str]:
        yield _format_ndjson({
            "type": "transcript",
            "transcript": transcript,
            "timings_ms": dict(timings),
        })
        yield from _stream_turn_events(
            turn_id=turn_id,
            turn_started=turn_started,
            session_id=session_id,
            result=result,
            voice_mode=voice_mode,
            timings=timings,
            transcript=transcript,
        )

    return StreamingResponse(
        stream_with_transcript(),
        media_type="application/x-ndjson",
    )


@app.get("/api/conversations/{session_id}")
def get_conversation(session_id: str):
    with SessionLocal() as db:
        row = db.scalar(
            select(models.ConversationSession).where(
                models.ConversationSession.id == session_id
            )
        )

        if not row:
            raise HTTPException(status_code=404, detail="Conversation not found.")

        state = json.loads(row.state_json)

    return {
        "session_id": session_id,
        "history": state["conversation_history"],
    }


@app.post("/api/reservations")
def create_reservation(payload: ReservationCreateRequest):
    from backend.app.services.reservation_service import create_reservation

    with SessionLocal() as db:
        try:
            return create_reservation(db, payload.model_dump())
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/api/reservations")
def list_reservations():
    with SessionLocal() as db:
        rows = db.scalars(
            select(models.Reservation).order_by(models.Reservation.id.desc())
        ).all()

        return [
            {
                "booking_reference": row.booking_reference,
                "status": row.status,
                "check_in": str(row.check_in),
                "check_out": str(row.check_out),
                "simulated": True,
            }
            for row in rows
        ]


@app.post("/api/reservations/lookup")
def lookup_reservation(payload: ReservationLookupRequest):
    from backend.app.services.reservation_service import get_reservation

    with SessionLocal() as db:
        try:
            return get_reservation(db, payload.booking_reference, payload.contact_number)
        except LookupError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/api/reservations/modify")
def modify_reservation(payload: ReservationModifyRequest):
    from backend.app.services.reservation_service import modify_reservation

    with SessionLocal() as db:
        try:
            return modify_reservation(db, payload.model_dump())
        except LookupError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/api/reservations/cancel")
def cancel_reservation(payload: ReservationCancelRequest):
    from backend.app.services.reservation_service import cancel_reservation

    with SessionLocal() as db:
        try:
            return cancel_reservation(
                db,
                payload.booking_reference,
                payload.contact_number,
                payload.confirmed,
            )
        except LookupError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    language: str = "en"


@app.post("/api/speech/synthesize")
async def synthesize_speech(payload: SpeechRequest):
    turn_id = uuid.uuid4().hex
    started_at = time.perf_counter()

    try:
        audio = await run_in_threadpool(gemini_service.synthesize, payload.text)
    except Exception as error:
        category = gemini_error_category(error)
        LOGGER.warning(
            "TTS generation failed turn_id=%s category=%s error_type=%s",
            turn_id,
            category,
            type(error).__name__,
        )
        if category == "quota":
            raise HTTPException(status_code=429, detail="Speech generation quota is exhausted.") from error
        if category == "authentication":
            raise HTTPException(status_code=503, detail="Speech generation is not configured.") from error
        if category == "timeout":
            raise HTTPException(status_code=504, detail="Speech generation timed out. Please try again.") from error
        raise HTTPException(status_code=503, detail="Speech generation is temporarily unavailable.") from error

    LOGGER.info(
        "timing stage=text_to_speech turn_id=%s outcome=%s duration_ms=%d",
        turn_id,
        "success" if audio else "empty",
        round((time.perf_counter() - started_at) * 1000),
    )

    if audio is None:
        raise HTTPException(status_code=503, detail="Speech generation is unavailable.")

    return {
        "audio_base64": base64.b64encode(audio).decode("ascii"),
        "mime_type": "audio/wav",
    }
