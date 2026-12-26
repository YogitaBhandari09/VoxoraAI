import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def canonical_arguments_hash(arguments: dict) -> str:
    encoded = json.dumps(
        arguments,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class LiveCallError(Exception):
    def __init__(self, status_code: int, detail: str, code: str = "live_call_error"):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.code = code


class LiveCallNotFoundError(LiveCallError):
    def __init__(self):
        super().__init__(404, "Live call not found.", "call_not_found")


class LiveCallUnauthorizedError(LiveCallError):
    def __init__(self, detail: str = "Invalid live call credentials."):
        super().__init__(401, detail, "call_unauthorized")


class LiveCallExpiredError(LiveCallError):
    def __init__(self, detail: str = "This live call has ended or expired."):
        super().__init__(410, detail, "call_expired")


class LiveCallLimitError(LiveCallError):
    def __init__(self, detail: str, status_code: int = 429, code: str = "call_limit"):
        super().__init__(status_code, detail, code)


class ToolCallConflictError(LiveCallError):
    def __init__(self):
        super().__init__(
            409,
            "A tool call with this id was already used with different arguments.",
            "tool_call_conflict",
        )


@dataclass
class PendingConfirmation:
    confirmation_id: str
    action_type: str
    payload: dict
    expires_at: float
    created_at: float = field(default_factory=time.time)


@dataclass
class ToolCacheEntry:
    tool_name: str
    arguments_hash: str
    response: dict


@dataclass
class LiveCall:
    call_id: str
    session_id: str
    language: str
    interaction_id: str
    auth_token: str
    token_expires_at: float
    created_at: float
    deadline: float
    max_duration_seconds: int
    token_hash: str
    ended: bool = False
    end_reason: str | None = None
    ended_at: float | None = None
    reconnects: int = 0
    tool_calls: int = 0
    tool_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    transcript_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    telemetry_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    control_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    idempotency: dict[str, ToolCacheEntry] = field(default_factory=dict, repr=False)
    pending_confirmations: dict[str, PendingConfirmation] = field(
        default_factory=dict, repr=False
    )
    transcript_ids: set[str] = field(default_factory=set, repr=False)
    telemetry: list[dict] = field(default_factory=list, repr=False)

    def current_auth_token(self) -> str | None:
        if self.ended or time.time() >= self.deadline:
            return None
        return self.auth_token

    def update_auth_token(self, auth_token: str, expires_at: str | float) -> None:
        self.auth_token = auth_token
        self.token_expires_at = _parse_expires_at(expires_at)

    def cache_lookup(
        self, tool_call_id: str, tool_name: str, arguments_hash: str
    ) -> dict | None:
        entry = self.idempotency.get(tool_call_id)
        if entry is None:
            return None
        if entry.tool_name != tool_name or entry.arguments_hash != arguments_hash:
            raise ToolCallConflictError()
        return json.loads(json.dumps(entry.response))

    def cache_store(
        self,
        tool_call_id: str,
        tool_name: str,
        arguments_hash: str,
        response: dict,
    ) -> None:
        self.idempotency[tool_call_id] = ToolCacheEntry(
            tool_name=tool_name,
            arguments_hash=arguments_hash,
            response=json.loads(json.dumps(response, default=str)),
        )

    def create_confirmation(
        self, action_type: str, payload: dict, ttl_seconds: int
    ) -> str:
        now = time.time()
        self._prune_confirmations(now)
        if len(self.pending_confirmations) >= 12:
            oldest = min(
                self.pending_confirmations.values(), key=lambda item: item.created_at
            )
            self.pending_confirmations.pop(oldest.confirmation_id, None)
        confirmation_id = "conf_" + secrets.token_urlsafe(18)
        self.pending_confirmations[confirmation_id] = PendingConfirmation(
            confirmation_id=confirmation_id,
            action_type=action_type,
            payload=payload,
            expires_at=now + ttl_seconds,
        )
        return confirmation_id

    def get_confirmation(self, confirmation_id: str) -> PendingConfirmation | None:
        self._prune_confirmations(time.time())
        pending = self.pending_confirmations.get(confirmation_id)
        if pending and pending.action_type and pending.expires_at > time.time():
            return pending
        return None

    def consume_confirmation(self, confirmation_id: str) -> None:
        self.pending_confirmations.pop(confirmation_id, None)

    def _prune_confirmations(self, now: float) -> None:
        expired = [
            key
            for key, item in self.pending_confirmations.items()
            if item.expires_at <= now
        ]
        for key in expired:
            self.pending_confirmations.pop(key, None)

    def claim_transcript_ids(
        self, messages: list[dict], max_entries: int
    ) -> tuple[list[dict], int]:
        """Deduplicate and budget transcript messages for one call."""

        accepted: list[dict] = []
        for message in messages:
            transcript_id = str(message.get("transcript_id") or "").strip()
            if transcript_id and transcript_id in self.transcript_ids:
                continue
            if len(self.transcript_ids) >= max_entries:
                raise LiveCallLimitError(
                    "This call has reached its transcript limit.",
                    413,
                    "transcript_limit",
                )
            if transcript_id:
                self.transcript_ids.add(transcript_id)
            accepted.append(message)
        return accepted, len(accepted)


def _parse_expires_at(value: str | float | int) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return time.time() + 1800
    try:
        return float(text)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return time.time() + 1800
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


class LiveCallRegistry:
    def __init__(self) -> None:
        self._calls: dict[str, LiveCall] = {}
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._calls)

    def _prune(self, now: float) -> None:
        stale = []
        for call_id, call in self._calls.items():
            expired = now >= call.deadline
            if expired and not call.ended:
                call.ended = True
                call.end_reason = "expired"
                call.ended_at = now
            if call.ended and call.ended_at is not None and now - call.ended_at > 300:
                stale.append(call_id)
        for call_id in stale:
            self._calls.pop(call_id, None)

    def active_count(self) -> int:
        now = time.time()
        with self._lock:
            self._prune(now)
            return sum(
                1
                for call in self._calls.values()
                if not call.ended and now < call.deadline
            )

    def ensure_capacity(
        self, session_id: str, max_active_calls: int, now: float | None = None
    ) -> None:
        now = now or time.time()
        with self._lock:
            self._prune(now)
            active = [
                call
                for call in self._calls.values()
                if not call.ended and now < call.deadline
            ]
            if any(call.session_id == session_id for call in active):
                raise LiveCallLimitError(
                    "A live call is already active for this conversation. End it before starting another.",
                    409,
                    "session_call_active",
                )
            if len(active) >= max_active_calls:
                raise LiveCallLimitError(
                    "Live voice is busy right now. Please try again shortly or use classic voice.",
                    503,
                    "live_capacity",
                )

    def add_call(self, call: LiveCall, max_active_calls: int) -> None:
        now = time.time()
        with self._lock:
            self._prune(now)
            active = [
                item
                for item in self._calls.values()
                if not item.ended and now < item.deadline
            ]
            if any(item.session_id == call.session_id for item in active):
                raise LiveCallLimitError(
                    "A live call is already active for this conversation.",
                    409,
                    "session_call_active",
                )
            if len(active) >= max_active_calls:
                raise LiveCallLimitError(
                    "Live voice is busy right now. Please try again shortly.",
                    503,
                    "live_capacity",
                )
            self._calls[call.call_id] = call

    def authenticate(self, call_id: str, call_token: str | None) -> LiveCall:
        if not call_token or len(call_token) > 256:
            raise LiveCallUnauthorizedError()
        now = time.time()
        with self._lock:
            self._prune(now)
            call = self._calls.get(call_id)
            if call is None:
                raise LiveCallNotFoundError()
            if not hmac.compare_digest(call.token_hash, token_hash(call_token)):
                raise LiveCallUnauthorizedError()
            if call.ended:
                raise LiveCallExpiredError()
            if now >= call.deadline:
                call.ended = True
                call.end_reason = "expired"
                call.ended_at = now
                raise LiveCallExpiredError(
                    "This live call has reached its time limit. Please start a new call."
                )
            return call

    def authenticate_for_end(self, call_id: str, call_token: str | None) -> LiveCall:
        if not call_token or len(call_token) > 256:
            raise LiveCallUnauthorizedError()
        with self._lock:
            call = self._calls.get(call_id)
            if call is None:
                raise LiveCallNotFoundError()
            if not hmac.compare_digest(call.token_hash, token_hash(call_token)):
                raise LiveCallUnauthorizedError()
            return call

    def get(self, call_id: str) -> LiveCall | None:
        with self._lock:
            return self._calls.get(call_id)

    def end_call(self, call_id: str, reason: str) -> LiveCall | None:
        now = time.time()
        with self._lock:
            call = self._calls.get(call_id)
            if call is None:
                return None
            if not call.ended:
                call.ended = True
                call.end_reason = reason
                call.ended_at = now
            return call

    def clear(self) -> None:
        with self._lock:
            self._calls.clear()


registry = LiveCallRegistry()
