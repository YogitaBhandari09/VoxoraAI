import logging
import os
import re
import secrets
import time
from typing import Any, Callable, Literal

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from backend.app.agent.live_tools import (
    TOOL_DECLARATIONS,
    execute_live_tool,
)
from backend.app.agent.prompts import build_live_system_instruction
from backend.app.core.config import FRONTEND_URL, get_live_settings
from backend.app.services import conversation_state
from backend.app.services.live_provider import (
    LiveProviderClient,
    LiveProviderError,
    _bare_interaction_id,
)
from backend.app.services.live_sessions import (
    LiveCall,
    LiveCallError,
    registry,
    token_hash,
    _parse_expires_at,
)


LOGGER = logging.getLogger("resortvoice.live")

router = APIRouter(prefix="/api/live", tags=["live"])

# Tests replace this factory with an in-process fake; production uses REST.
provider_factory: Callable[..., Any] | None = None

_TELEMETRY_EVENT_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_TELEMETRY_TURN_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_TELEMETRY_STATUSES = {
    "connecting",
    "connected",
    "listening",
    "thinking",
    "speaking",
    "interrupted",
    "reconnecting",
    "ended",
    "ready",
    "closed",
    "error",
    "started",
    "stopped",
}
_TELEMETRY_CATEGORIES = {
    "browser",
    "network",
    "provider",
    "backend_tool",
    "playback",
    "frontend",
    "quota",
    "authentication",
    "timeout",
    "temporary_outage",
    "unavailable",
    "provider_error",
    "user",
    "system",
}


def _allowed_origins() -> set[str]:
    origins = {
        os.getenv("FRONTEND_URL", FRONTEND_URL).rstrip("/"),
        "https://voxora-ai-theta.vercel.app",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    }
    extra = os.getenv("LIVE_ALLOWED_ORIGINS", "")
    for item in extra.split(","):
        cleaned = item.strip().rstrip("/")
        if cleaned:
            origins.add(cleaned)
    return origins


def _validate_origin(request: Request) -> None:
    """Reject live API calls coming from an origin other than our app."""

    origin = (request.headers.get("origin") or "").strip().rstrip("/")
    if not origin:
        # Same-origin and server-side clients may omit Origin. Browsers always
        # send it on cross-origin POSTs, which is what this check protects.
        return
    if origin not in _allowed_origins():
        raise HTTPException(
            status_code=403,
            detail="This origin is not allowed to start or control live voice calls.",
        )


def _http_error(error: LiveProviderError) -> HTTPException:
    status_code = {
        "authentication": 503,
        "quota": 429,
        "unavailable": 503,
        "timeout": 504,
        "temporary_outage": 503,
    }.get(error.category, 502)
    return HTTPException(status_code=status_code, detail=error.safe_message)


def _call_error(error: LiveCallError) -> HTTPException:
    return HTTPException(status_code=error.status_code, detail=error.detail)


def _make_provider(settings) -> Any:
    if provider_factory is not None:
        return provider_factory(settings)
    return LiveProviderClient(settings=settings)


def _close_provider(provider) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            LOGGER.warning("live_provider operation=close outcome=failed")


def _revoke_best_effort(interaction_id: str, auth_token: str | None) -> None:
    if not auth_token:
        return
    provider = None
    try:
        provider = _make_provider(get_live_settings())
        provider.revoke_auth_token(interaction_id, auth_token)
    except Exception:
        LOGGER.warning("live_provider operation=revoke_auth_token outcome=skipped")
    finally:
        if provider is not None:
            _close_provider(provider)


def _authenticate(call_id: str, x_call_token: str | None) -> LiveCall:
    try:
        return registry.authenticate(call_id, x_call_token)
    except LiveCallError as error:
        raise _call_error(error) from error


class LiveCallCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=8, max_length=128)
    language: Literal["en", "hi"] = "en"


class LiveToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_call_id: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)


class LiveTranscriptMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transcript_id: str = Field(min_length=1, max_length=128)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=6000)
    turn_id: str | None = Field(default=None, max_length=64)


class LiveTranscriptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[LiveTranscriptMessage] = Field(min_length=1, max_length=20)


class LiveTelemetryEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: str = Field(min_length=1, max_length=64)
    turn_id: str | None = Field(default=None, max_length=64)
    duration_ms: int | None = Field(default=None, ge=0, le=3_600_000)
    status: str | None = Field(default=None, max_length=32)
    category: str | None = Field(default=None, max_length=32)
    count: int | None = Field(default=None, ge=0, le=1_000_000)


class LiveTelemetryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[LiveTelemetryEvent] = Field(min_length=1, max_length=40)


@router.get("/status")
def live_status():
    settings = get_live_settings()
    return {
        "enabled": settings.enabled,
        "provider_configured": bool(settings.api_key),
        "model": settings.model,
        "transport": "webrtc",
        "api_version": "v1beta",
        "max_call_seconds": settings.max_call_seconds,
        "token_ttl_seconds": settings.token_ttl_seconds,
    }


@router.post("/calls")
def create_live_call(payload: LiveCallCreateRequest, request: Request):
    _validate_origin(request)
    settings = get_live_settings()
    if not settings.enabled:
        raise HTTPException(
            status_code=503,
            detail=(
                "Live voice is currently disabled on the server. "
                "Please use classic voice or text."
            ),
        )
    if not settings.api_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "Live voice is not configured on the server. "
                "Please use classic voice or text."
            ),
        )

    state = conversation_state.get_session_state(payload.session_id)
    if state is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found. Start a conversation first.",
        )

    try:
        registry.ensure_capacity(payload.session_id, settings.max_active_calls)
    except LiveCallError as error:
        raise _call_error(error) from error

    system_instruction = build_live_system_instruction(
        payload.language,
        state.get("conversation_history", []),
        state.get("guest_information", {}),
        history_limit=settings.history_limit,
    )

    provider = _make_provider(settings)
    interaction_id = ""
    minted: dict[str, Any] = {}
    try:
        interaction = provider.create_interaction(
            system_instruction=system_instruction,
            tools=TOOL_DECLARATIONS,
            language=payload.language,
        )
        interaction_id = _bare_interaction_id(interaction["id"])
        if not interaction_id:
            raise LiveProviderError(
                "provider_error",
                "Live voice could not be started. Please use classic voice or text.",
                status_code=502,
            )
        minted = provider.mint_auth_token(interaction_id)
    except LiveProviderError as error:
        raise _http_error(error) from error
    finally:
        _close_provider(provider)

    now = time.time()
    call_id = "call_" + secrets.token_urlsafe(18)
    call_token = secrets.token_urlsafe(32)
    expires_at = minted.get("expires_at") or (now + settings.token_ttl_seconds)
    call = LiveCall(
        call_id=call_id,
        session_id=payload.session_id,
        language=payload.language,
        interaction_id=interaction_id,
        auth_token=minted["auth_token"],
        token_expires_at=_parse_expires_at(expires_at),
        created_at=now,
        deadline=now + settings.max_call_seconds,
        max_duration_seconds=settings.max_call_seconds,
        token_hash=token_hash(call_token),
    )

    try:
        registry.add_call(call, settings.max_active_calls)
    except LiveCallError as error:
        _revoke_best_effort(interaction_id, minted.get("auth_token"))
        raise _call_error(error) from error

    LOGGER.info(
        "live_call_created call_id=%s session_id=%s model=%s language=%s",
        call_id,
        payload.session_id,
        settings.model,
        payload.language,
    )
    return {
        "call_id": call_id,
        "call_token": call_token,
        "interaction_id": interaction_id,
        "auth_token": minted["auth_token"],
        "expires_at": expires_at,
        "model": settings.model,
        "language": payload.language,
        "session_id": payload.session_id,
        "max_call_seconds": settings.max_call_seconds,
        "api_version": "v1beta",
    }


@router.post("/calls/{call_id}/tools/{tool_name}")
def run_live_tool(
    call_id: str,
    tool_name: str,
    payload: LiveToolRequest,
    request: Request,
    x_call_token: str | None = Header(default=None, alias="X-Call-Token"),
):
    _validate_origin(request)
    call = _authenticate(call_id, x_call_token)
    try:
        execution = execute_live_tool(
            call,
            tool_name,
            payload.tool_call_id,
            payload.arguments,
        )
    except LiveCallError as error:
        LOGGER.warning(
            "live_tool_rejected call_id=%s tool=%s code=%s",
            call_id,
            tool_name[:64],
            error.code,
        )
        raise _call_error(error) from error

    return {
        "tool_call_id": execution.tool_call_id,
        "name": execution.name,
        "result": execution.result,
        "is_error": execution.is_error,
        "cached": execution.cached,
        "duration_ms": execution.duration_ms,
    }


@router.post("/calls/{call_id}/transcripts")
def save_live_transcripts(
    call_id: str,
    payload: LiveTranscriptRequest,
    request: Request,
    x_call_token: str | None = Header(default=None, alias="X-Call-Token"),
):
    _validate_origin(request)
    call = _authenticate(call_id, x_call_token)
    settings = get_live_settings()
    messages = [item.model_dump() for item in payload.messages]
    try:
        with call.transcript_lock:
            accepted, _ = call.claim_transcript_ids(
                messages, settings.max_transcript_entries
            )
            stored = conversation_state.append_transcript_messages(
                call.session_id,
                [
                    {
                        "role": item["role"],
                        "content": str(item["content"]).strip(),
                    }
                    for item in accepted
                ],
            )
    except LiveCallError as error:
        raise _call_error(error) from error

    return {
        "accepted": len(accepted),
        "stored": stored,
        "session_id": call.session_id,
    }


@router.post("/calls/{call_id}/telemetry")
def record_live_telemetry(
    call_id: str,
    payload: LiveTelemetryRequest,
    request: Request,
    x_call_token: str | None = Header(default=None, alias="X-Call-Token"),
):
    _validate_origin(request)
    call = _authenticate(call_id, x_call_token)
    accepted = 0
    with call.telemetry_lock:
        for event in payload.events:
            if not _TELEMETRY_EVENT_RE.fullmatch(event.event):
                continue
            if event.turn_id and not _TELEMETRY_TURN_RE.fullmatch(event.turn_id):
                continue
            if event.status and event.status not in _TELEMETRY_STATUSES:
                continue
            if event.category and event.category not in _TELEMETRY_CATEGORIES:
                continue
            record = {
                "event": event.event,
                "turn_id": event.turn_id,
                "duration_ms": event.duration_ms,
                "status": event.status,
                "category": event.category,
                "count": event.count,
            }
            if len(call.telemetry) < 400:
                call.telemetry.append(record)
            LOGGER.info(
                "live_telemetry call_id=%s event=%s turn_id=%s duration_ms=%s "
                "status=%s category=%s",
                call_id,
                event.event,
                event.turn_id,
                event.duration_ms,
                event.status,
                event.category,
            )
            accepted += 1
    return {"accepted": accepted}


@router.post("/calls/{call_id}/reconnect-token")
def reconnect_live_call(
    call_id: str,
    request: Request,
    x_call_token: str | None = Header(default=None, alias="X-Call-Token"),
):
    _validate_origin(request)
    call = _authenticate(call_id, x_call_token)
    settings = get_live_settings()
    with call.control_lock:
        if call.ended:
            raise HTTPException(
                status_code=410,
                detail="This live call has ended. Start a new call to continue.",
            )
        if call.reconnects >= settings.max_reconnects:
            raise HTTPException(
                status_code=429,
                detail="Too many reconnections for this call. Please start a new call.",
            )
        remaining = call.deadline - time.time()
        if remaining <= 5:
            raise HTTPException(
                status_code=410,
                detail="This live call has reached its time limit. Please start a new call.",
            )
        ttl_seconds = max(5, int(min(settings.token_ttl_seconds, remaining)))
        provider = _make_provider(settings)
        try:
            minted = provider.mint_auth_token(
                call.interaction_id, ttl_seconds=ttl_seconds
            )
        except LiveProviderError as error:
            raise _http_error(error) from error
        finally:
            _close_provider(provider)

        previous_token = call.auth_token
        expires_at = minted.get("expires_at") or (time.time() + ttl_seconds)
        call.update_auth_token(minted["auth_token"], expires_at)
        call.reconnects += 1
        reconnects = call.reconnects

    if previous_token and previous_token != call.auth_token:
        _revoke_best_effort(call.interaction_id, previous_token)

    LOGGER.info(
        "live_call_reconnect_token call_id=%s reconnects=%d",
        call_id,
        reconnects,
    )
    return {
        "call_id": call.call_id,
        "interaction_id": call.interaction_id,
        "auth_token": call.auth_token,
        "expires_at": expires_at,
        "reconnects": reconnects,
    }


@router.post("/calls/{call_id}/end")
def end_live_call(
    call_id: str,
    request: Request,
    x_call_token: str | None = Header(default=None, alias="X-Call-Token"),
):
    _validate_origin(request)
    try:
        call = registry.authenticate_for_end(call_id, x_call_token)
    except LiveCallError as error:
        raise _call_error(error) from error

    already_ended = call.ended
    if not already_ended:
        reason = "expired" if time.time() >= call.deadline else "client_ended"
        registry.end_call(call_id, reason)
        _revoke_best_effort(call.interaction_id, call.auth_token)
        LOGGER.info(
            "live_call_ended call_id=%s reason=%s duration_ms=%d reconnects=%d tool_calls=%d",
            call_id,
            reason,
            round(max(0.0, time.time() - call.created_at) * 1000),
            call.reconnects,
            call.tool_calls,
        )

    return {
        "call_id": call.call_id,
        "ended": True,
        "already_ended": already_ended,
        "reason": call.end_reason,
        "duration_ms": round(max(0.0, (call.ended_at or time.time()) - call.created_at) * 1000),
    }
