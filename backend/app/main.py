
import base64
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from collections.abc import Iterator

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from backend.app.core.config import FRONTEND_URL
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
from backend.app.agent.graph import build_graph
from backend.app.services.gemini_service import GeminiService
from backend.app.services.audio_validation import MAX_AUDIO_BYTES, validate_audio
from backend.app.services.reservation_service import seed_inventory
from shared.gemini_runtime import gemini_error_category


LOGGER = logging.getLogger("resortvoice.performance")
gemini_service = GeminiService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)

    with SessionLocal() as db:
        seed_inventory(db)

    yield


app = FastAPI(
    title="ResortVoice AI",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        FRONTEND_URL,
        "https://voxora-ai-theta.vercel.app",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "ResortVoice AI",
    }


@app.post("/api/conversations/start")
def start_conversation(payload: StartConversationRequest):
    session_id = str(uuid.uuid4())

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
        "response": (
            "Good afternoon! Welcome to The Palm Grove Resort. "
            "How may I assist you today?"
        ),
    }


graph = build_graph()


def save_state(session_id: str, result: dict):
    with SessionLocal() as db:
        row = db.scalar(
            select(models.ConversationSession).where(
                models.ConversationSession.id == session_id
            )
        )

        if row:
            row.state_json = json.dumps(
                {
                    "guest_information": result.get(
                        "guest_information", {}
                    ),
                    "conversation_history": result.get(
                        "conversation_history", []
                    ),
                },
                ensure_ascii=False,
            )
            db.commit()


@app.post("/api/conversations/message")
async def send_message(payload: MessageRequest):
    turn_id = uuid.uuid4().hex
    started_at = time.perf_counter()
    graph_started = time.perf_counter()

    result = await run_in_threadpool(
        graph.invoke,
        {
            "session_id": payload.session_id,
            "message": payload.message,
            "language": payload.language,
        },
    )

    LOGGER.info(
        "timing stage=langgraph_execution turn_id=%s "
        "outcome=success duration_ms=%d",
        turn_id,
        round((time.perf_counter() - graph_started) * 1000),
    )

    save_state(payload.session_id, result)

    LOGGER.info(
        "timing stage=turn_total turn_id=%s "
        "outcome=success duration_ms=%d",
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
    graph_started = time.perf_counter()

    result = await run_in_threadpool(
        graph.invoke,
        {
            "session_id": payload.session_id,
            "message": payload.message,
            "language": payload.language,
            "stream_response": True,
        },
    )

    LOGGER.info(
        "timing stage=langgraph_execution turn_id=%s "
        "outcome=success duration_ms=%d",
        turn_id,
        round((time.perf_counter() - graph_started) * 1000),
    )

    base_result = {
        "session_id": payload.session_id,
        "intent": result["current_intent"],
        "booking_status": result.get("booking_status"),
        "availability": result.get("availability_results", []),
    }

    def event_stream() -> Iterator[str]:
        started_at = time.perf_counter()
        accumulated: list[str] = []
        prompt = result.get("gemini_prompt")

        if prompt:
            first_text = True

            try:
                for text in gemini_service.generate_stream(prompt):
                    if first_text:
                        LOGGER.info(
                            "timing stage=time_to_first_streamed_text "
                            "turn_id=%s duration_ms=%d",
                            turn_id,
                            round(
                                (time.perf_counter() - started_at) * 1000
                            ),
                        )
                        first_text = False

                    accumulated.append(text)

                    yield (
                        json.dumps(
                            {"type": "text", "text": text},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            except Exception as error:
                category = gemini_error_category(error)

                fallback = (
                    "I am sorry, the online assistant is temporarily "
                    "unavailable. Please try again or ask our front desk."
                )

                LOGGER.warning(
                    "Gemini stream failed turn_id=%s category=%s",
                    turn_id,
                    category,
                )

                accumulated[:] = [fallback]

                yield (
                    json.dumps(
                        {"type": "text", "text": fallback},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        else:
            final_response = result.get("final_response", "")

            if final_response:
                accumulated.append(final_response)

                yield (
                    json.dumps(
                        {"type": "text", "text": final_response},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        response = "".join(accumulated).strip()

        if response:
            result["final_response"] = response

            if prompt:
                result["conversation_history"] = (
                    result["conversation_history"]
                    + [{"role": "assistant", "content": response}]
                )

            save_state(payload.session_id, result)

        yield (
            json.dumps(
                {
                    **base_result,
                    "type": "done",
                    "response": response,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        LOGGER.info(
            "timing stage=turn_total turn_id=%s "
            "outcome=success duration_ms=%d",
            turn_id,
            round((time.perf_counter() - graph_started) * 1000),
        )

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
    )


@app.post("/api/conversations/audio")
async def send_audio(
    session_id: str = Form(...),
    language: str = Form("en"),
    audio: UploadFile = File(...),
):
    turn_id = uuid.uuid4().hex
    upload_started = time.perf_counter()

    content_buffer = bytearray()
    while len(content_buffer) <= MAX_AUDIO_BYTES:
        remaining = MAX_AUDIO_BYTES + 1 - len(content_buffer)
        chunk = await audio.read(min(64 * 1024, remaining))
        if not chunk:
            break
        content_buffer.extend(chunk)
    if len(content_buffer) > MAX_AUDIO_BYTES:
        await audio.close()
        raise HTTPException(
            status_code=413,
            detail="The recording exceeds the 8 MB size limit.",
        )
    await audio.close()
    content = bytes(content_buffer)
    mime_type = (audio.content_type or "").split(";", 1)[0].strip().lower()

    LOGGER.info(
        "timing stage=audio_upload turn_id=%s "
        "outcome=success duration_ms=%d",
        turn_id,
        round((time.perf_counter() - upload_started) * 1000),
    )

    try:
        validate_audio(content, audio.content_type or "")

    except ValueError as error:
        message = str(error)

        status_code = (
            413 if "8 MB" in message
            else 415 if "Unsupported" in message
            else 422
        )

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from error

    transcription_started = time.perf_counter()

    try:
        transcript = await run_in_threadpool(
            gemini_service.transcribe,
            content,
            mime_type,
            "Conversation language: " + language,
        )

    except Exception as error:
        category = gemini_error_category(error)

        LOGGER.warning(
            "Speech transcription failed turn_id=%s category=%s",
            turn_id,
            category,
        )

        if category == "quota":
            raise HTTPException(
                status_code=429,
                detail=(
                    "Speech transcription quota is exhausted. "
                    "Please continue by text."
                ),
            ) from error

        if category == "authentication":
            raise HTTPException(
                status_code=503,
                detail=(
                    "Speech transcription is not configured. "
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

    LOGGER.info(
        "timing stage=speech_transcription turn_id=%s "
        "outcome=success duration_ms=%d",
        turn_id,
        round((time.perf_counter() - transcription_started) * 1000),
    )

    if not transcript:
        raise HTTPException(
            status_code=422,
            detail="Could not transcribe the recording.",
        )

    result = await send_message(
        MessageRequest(
            session_id=session_id,
            message=transcript,
            language="hi" if language == "hi" else "en",
        )
    )

    return {
        **result,
        "transcript": transcript,
    }


@app.get("/api/conversations/{session_id}")
def get_conversation(session_id: str):
    with SessionLocal() as db:
        row = db.scalar(
            select(models.ConversationSession).where(
                models.ConversationSession.id == session_id
            )
        )

        if not row:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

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
            raise HTTPException(
                status_code=409,
                detail=str(error),
            ) from error


@app.get("/api/reservations")
def list_reservations():
    with SessionLocal() as db:
        rows = db.scalars(
            select(models.Reservation).order_by(
                models.Reservation.id.desc()
            )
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
            return get_reservation(
                db,
                payload.booking_reference,
                payload.contact_number,
            )

        except LookupError as error:
            raise HTTPException(
                status_code=404,
                detail=str(error),
            ) from error


@app.post("/api/reservations/modify")
def modify_reservation(payload: ReservationModifyRequest):
    from backend.app.services.reservation_service import modify_reservation

    with SessionLocal() as db:
        try:
            return modify_reservation(db, payload.model_dump())

        except LookupError as error:
            raise HTTPException(
                status_code=404,
                detail=str(error),
            ) from error

        except ValueError as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            ) from error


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
            raise HTTPException(
                status_code=404,
                detail=str(error),
            ) from error

        except ValueError as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            ) from error


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    language: str = "en"


@app.post("/api/speech/synthesize")
async def synthesize_speech(payload: SpeechRequest):
    turn_id = uuid.uuid4().hex
    started_at = time.perf_counter()

    try:
        audio = await run_in_threadpool(
            gemini_service.synthesize,
            payload.text,
        )

    except Exception as error:
        category = gemini_error_category(error)

        LOGGER.warning(
            "TTS generation failed turn_id=%s category=%s",
            turn_id,
            category,
        )

        if category == "quota":
            raise HTTPException(
                status_code=429,
                detail="Speech generation quota is exhausted.",
            ) from error

        if category == "authentication":
            raise HTTPException(
                status_code=503,
                detail="Speech generation is not configured.",
            ) from error

        if category == "timeout":
            raise HTTPException(
                status_code=504,
                detail="Speech generation timed out. Please try again.",
            ) from error

        raise HTTPException(
            status_code=503,
            detail="Speech generation is temporarily unavailable.",
        ) from error

    LOGGER.info(
        "timing stage=text_to_speech turn_id=%s "
        "outcome=%s duration_ms=%d",
        turn_id,
        "success" if audio else "empty",
        round((time.perf_counter() - started_at) * 1000),
    )

    if audio is None:
        raise HTTPException(
            status_code=503,
            detail="Speech generation is unavailable.",
        )

    return {
        "audio_base64": base64.b64encode(audio).decode("ascii"),
        "mime_type": "audio/wav",
    }
