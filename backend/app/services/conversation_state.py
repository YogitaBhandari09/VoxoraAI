import json
import threading
from typing import Callable

from sqlalchemy import select

from backend.app.database.db import SessionLocal
from backend.app.models import models


STATE_LOCK = threading.RLock()


def _read_state(row: models.ConversationSession) -> dict:
    try:
        state = json.loads(row.state_json or "{}")
    except (TypeError, ValueError):
        state = {}
    if not isinstance(state, dict):
        state = {}
    state.setdefault("guest_information", {})
    state.setdefault("conversation_history", [])
    return state


def update_session_state(
    session_id: str,
    mutator: Callable[[dict], None],
) -> dict | None:
    """Atomically apply a change to a conversation's persistent state."""

    with STATE_LOCK:
        with SessionLocal() as db:
            row = db.scalar(
                select(models.ConversationSession).where(
                    models.ConversationSession.id == session_id
                )
            )
            if row is None:
                return None
            state = _read_state(row)
            mutator(state)
            row.state_json = json.dumps(state, ensure_ascii=False)
            db.commit()
            return state


def save_state_snapshot(session_id: str, result: dict) -> None:
    """Persist a full graph result without dropping newer transcript/tool data."""

    with STATE_LOCK:
        with SessionLocal() as db:
            row = db.scalar(
                select(models.ConversationSession).where(
                    models.ConversationSession.id == session_id
                )
            )
            if row is None:
                return
            row.state_json = json.dumps(
                {
                    "guest_information": result.get("guest_information", {}),
                    "conversation_history": result.get("conversation_history", []),
                },
                ensure_ascii=False,
            )
            db.commit()


def get_session_state(session_id: str) -> dict | None:
    with STATE_LOCK:
        with SessionLocal() as db:
            row = db.scalar(
                select(models.ConversationSession).where(
                    models.ConversationSession.id == session_id
                )
            )
            if row is None:
                return None
            return _read_state(row)


def session_exists(session_id: str) -> bool:
    return get_session_state(session_id) is not None


def append_transcript_messages(
    session_id: str,
    messages: list[dict],
) -> int:
    """Append finalized live-call transcript messages to persistent history."""

    added = 0

    def mutate(state: dict) -> None:
        nonlocal added
        history = state.get("conversation_history")
        if not isinstance(history, list):
            history = []
        for message in messages:
            role = message.get("role")
            content = str(message.get("content", "")).strip()
            if role not in {"user", "assistant"} or not content:
                continue
            history.append({"role": role, "content": content})
            added += 1
        state["conversation_history"] = history

    update_session_state(session_id, mutate)
    return added


def set_guest_information_fields(session_id: str, fields: dict) -> None:
    if not fields:
        return

    def mutate(state: dict) -> None:
        guest_info = state.get("guest_information")
        if not isinstance(guest_info, dict):
            guest_info = {}
        for key, value in fields.items():
            if value not in (None, ""):
                guest_info[key] = value
        state["guest_information"] = guest_info

    update_session_state(session_id, mutate)
