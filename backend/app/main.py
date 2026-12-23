import base64
import json
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from backend.app.core.config import FRONTEND_URL
from backend.app.database.db import SessionLocal, engine
from backend.app.database.db import Base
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
from backend.app.services.audio_validation import validate_audio
from backend.app.services.reservation_service import seed_inventory

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        seed_inventory(db)
    yield


app = FastAPI(title="ResortVoice AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "ResortVoice AI"}


@app.post("/api/conversations/start")
def start_conversation(payload: StartConversationRequest):
    session_id = str(uuid.uuid4())
    with SessionLocal() as db:
        db.add(models.ConversationSession(
            id=session_id,
            language=payload.language,
            state_json=json.dumps({"guest_information": {}, "conversation_history": []}),
        ))
        db.commit()
    return {"session_id": session_id, "response": "Good afternoon! Welcome to The Palm Grove Resort. How may I assist you today?"}


graph = build_graph()


def save_state(session_id: str, result: dict):
    with SessionLocal() as db:
        row = db.scalar(select(models.ConversationSession).where(models.ConversationSession.id == session_id))
        if row:
            row.state_json = json.dumps({
                "guest_information": result.get("guest_information", {}),
                "conversation_history": result.get("conversation_history", []),
            }, ensure_ascii=False)
            db.commit()


@app.post("/api/conversations/message")
async def send_message(payload: MessageRequest):
    result = await run_in_threadpool(
        graph.invoke,
        {
            "session_id": payload.session_id,
            "message": payload.message,
            "language": payload.language,
        },
    )
    save_state(payload.session_id, result)
    return {
        "session_id": payload.session_id,
        "response": result["final_response"],
        "intent": result["current_intent"],
        "booking_status": result.get("booking_status"),
        "availability": result.get("availability_results", []),
        "history": result.get("conversation_history", []),
    }


@app.post("/api/conversations/audio")
async def send_audio(
    session_id: str = Form(...),
    language: str = Form("en"),
    audio: UploadFile = File(...),
):
    content = await audio.read()
    try:
        validate_audio(content, audio.content_type or "")
    except ValueError as error:
        message = str(error)
        status_code = 413 if "8 MB" in message else 415 if "Unsupported" in message else 422
        raise HTTPException(status_code=status_code, detail=message) from error
    transcript = await run_in_threadpool(
        GeminiService().transcribe,
        content,
        (audio.content_type or "audio/webm").split(";")[0],
        "Conversation language: " + language,
    )
    if not transcript:
        raise HTTPException(status_code=422, detail="Could not transcribe the recording.")
    return await send_message(MessageRequest(
        session_id=session_id,
        message=transcript,
        language="hi" if language == "hi" else "en",
    )) | {"transcript": transcript}


@app.get("/api/conversations/{session_id}")
def get_conversation(session_id: str):
    with SessionLocal() as db:
        row = db.scalar(select(models.ConversationSession).where(models.ConversationSession.id == session_id))
        if not row:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        state = json.loads(row.state_json)
    return {"session_id": session_id, "history": state["conversation_history"]}


@app.post("/api/reservations")
def create_reservation(payload: ReservationCreateRequest):
    from backend.app.services.reservation_service import create_reservation
    with SessionLocal() as db:
        try:
            return create_reservation(db, payload.model_dump())
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error))


@app.get("/api/reservations")
def list_reservations():
    with SessionLocal() as db:
        rows = db.scalars(select(models.Reservation).order_by(models.Reservation.id.desc())).all()
        return [{
            "booking_reference": row.booking_reference,
            "status": row.status,
            "check_in": str(row.check_in),
            "check_out": str(row.check_out),
            "simulated": True,
        } for row in rows]


@app.post("/api/reservations/lookup")
def lookup_reservation(payload: ReservationLookupRequest):
    from backend.app.services.reservation_service import get_reservation
    with SessionLocal() as db:
        try:
            return get_reservation(db, payload.booking_reference, payload.contact_number)
        except LookupError as error:
            raise HTTPException(status_code=404, detail=str(error))


@app.post("/api/reservations/modify")
def modify_reservation(payload: ReservationModifyRequest):
    from backend.app.services.reservation_service import modify_reservation
    with SessionLocal() as db:
        try:
            return modify_reservation(db, payload.model_dump())
        except LookupError as error:
            raise HTTPException(status_code=404, detail=str(error))
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error))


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
            raise HTTPException(status_code=404, detail=str(error))
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error))


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    language: str = "en"


@app.post("/api/speech/synthesize")
async def synthesize_speech(payload: SpeechRequest):
    audio = await run_in_threadpool(GeminiService().synthesize, payload.text)
    if audio is None:
        raise HTTPException(status_code=503, detail="Speech generation is unavailable.")
    return {
        "audio_base64": base64.b64encode(audio).decode("ascii"),
        "mime_type": "audio/wav",
    }
