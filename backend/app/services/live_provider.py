import logging
from datetime import datetime, timezone

import httpx

from backend.app.core.config import LiveSettings, get_live_settings


LOGGER = logging.getLogger("resortvoice.live.provider")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com"


class LiveProviderError(Exception):
    """Safe provider failure carrying a user-facing category, never a secret."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: str | None = None,
    ):
        super().__init__(message)
        self.category = category
        self.safe_message = message
        self.status_code = status_code
        self.retry_after = retry_after


def _category_for_status(status_code: int, message: str = "") -> str:
    lowered = message.lower()
    if status_code in (401, 403) or "api key" in lowered:
        return "authentication"
    if status_code == 429 or "quota" in lowered or "resource exhausted" in lowered:
        return "quota"
    if status_code in (408, 500, 502, 503, 504):
        return "temporary_outage"
    if status_code == 404 or "not found" in lowered or "model" in lowered:
        return "unavailable"
    return "provider_error"


def _safe_message_for_category(category: str) -> str:
    if category == "authentication":
        return "Live voice is not configured on the server. Please use classic voice or text."
    if category == "quota":
        return "Live voice quota is temporarily exhausted. Please use classic voice or text."
    if category == "unavailable":
        return "The configured Live voice model is unavailable. Please use classic voice or text."
    if category == "temporary_outage":
        return "Live voice is temporarily unavailable. Please use classic voice or text."
    if category == "timeout":
        return "Live voice provider timed out. Please try again or use classic voice."
    return "Live voice could not be started. Please use classic voice or text."


def _bare_interaction_id(interaction_id: str) -> str:
    """Return the bare interaction id used in REST paths and WebRTC connect."""

    cleaned = str(interaction_id or "").strip().strip("/")
    if cleaned.startswith("interactions/"):
        cleaned = cleaned.split("interactions/", 1)[1].strip("/")
    return cleaned


class LiveProviderClient:
    """REST client for Gemini Live Interactions and interaction-scoped tokens.

    The installed Python SDK (google-genai 2.33.0) predates typed Live
    Interactions support and newer releases require Python 3.11+. This client
    follows the documented v1beta REST flow so the backend stays on Python 3.10
    while the API key remains server-only.
    """

    def __init__(
        self,
        settings: LiveSettings | None = None,
        http_client: httpx.Client | None = None,
        *,
        base_url: str = GEMINI_API_BASE,
    ):
        self.settings = settings or get_live_settings()
        self.base_url = base_url.rstrip("/")
        self._client = http_client
        self._owns_client = http_client is None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.settings.request_timeout_seconds,
                follow_redirects=False,
            )
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def _headers(self) -> dict[str, str]:
        if not self.settings.api_key:
            raise LiveProviderError(
                "authentication",
                _safe_message_for_category("authentication"),
                status_code=503,
            )
        return {
            "x-goog-api-key": self.settings.api_key,
            "Content-Type": "application/json",
        }

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        operation: str,
    ) -> dict:
        try:
            response = self.client.request(
                method,
                f"{self.base_url}{path}",
                headers=self._headers(),
                json=json_body,
            )
        except httpx.TimeoutException as error:
            LOGGER.warning(
                "live_provider operation=%s category=timeout error_type=%s",
                operation,
                type(error).__name__,
            )
            raise LiveProviderError(
                "timeout",
                _safe_message_for_category("timeout"),
                status_code=504,
            ) from error
        except httpx.HTTPError as error:
            LOGGER.warning(
                "live_provider operation=%s category=temporary_outage error_type=%s",
                operation,
                type(error).__name__,
            )
            raise LiveProviderError(
                "temporary_outage",
                _safe_message_for_category("temporary_outage"),
                status_code=503,
            ) from error

        if response.status_code >= 400:
            server_message = ""
            try:
                body = response.json()
                if isinstance(body, dict):
                    error = body.get("error")
                    if isinstance(error, dict):
                        server_message = str(error.get("message", ""))
                    elif error:
                        server_message = str(error)
            except ValueError:
                server_message = ""
            category = _category_for_status(response.status_code, server_message)
            # Never log keys, tokens, request payloads or raw provider messages.
            LOGGER.warning(
                "live_provider operation=%s status=%s category=%s",
                operation,
                response.status_code,
                category,
            )
            raise LiveProviderError(
                category,
                _safe_message_for_category(category),
                status_code=response.status_code,
                retry_after=response.headers.get("retry-after"),
            )

        try:
            data = response.json()
        except ValueError as error:
            raise LiveProviderError(
                "provider_error",
                _safe_message_for_category("provider_error"),
                status_code=502,
            ) from error
        if not isinstance(data, dict):
            raise LiveProviderError(
                "provider_error",
                _safe_message_for_category("provider_error"),
                status_code=502,
            )
        return data

    def create_interaction(
        self,
        *,
        system_instruction: str,
        tools: list[dict],
        language: str,
    ) -> dict:
        language_code = "hi-IN" if language == "hi" else "en-US"
        body = {
            "model": self.settings.model,
            "store": False,
            "system_instruction": system_instruction,
            "tools": tools,
            "generation_config": {
                "thinking_level": self.settings.thinking_level,
                "speech_config": [
                    {
                        "voice": self.settings.voice,
                        "language": language_code,
                    }
                ],
            },
        }
        data = self._request(
            "POST",
            "/v1beta/interactions",
            json_body=body,
            operation="create_interaction",
        )
        raw_id = data.get("id") or data.get("interaction_id")
        interaction_id = _bare_interaction_id(raw_id) if isinstance(raw_id, str) else ""
        if not interaction_id:
            raise LiveProviderError(
                "provider_error",
                _safe_message_for_category("provider_error"),
                status_code=502,
            )
        return {
            "id": interaction_id,
            "model": data.get("model") or self.settings.model,
        }

    def mint_auth_token(
        self,
        interaction_id: str,
        *,
        ttl_seconds: int | None = None,
    ) -> dict:
        ttl = ttl_seconds or self.settings.token_ttl_seconds
        expires_at = datetime.fromtimestamp(
            datetime.now(timezone.utc).timestamp() + ttl,
            tz=timezone.utc,
        ).isoformat().replace("+00:00", "Z")
        data = self._request(
            "POST",
            f"/v1beta/interactions/{_bare_interaction_id(interaction_id)}/auth_tokens",
            json_body={"expire_time": expires_at},
            operation="mint_auth_token",
        )
        token = data.get("auth_token") or data.get("name")
        if not isinstance(token, str) or not token.startswith("auth_tokens/"):
            # Never forward an unexpected value (for example if an endpoint
            # accidentally echoed a raw API key) to the browser.
            raise LiveProviderError(
                "provider_error",
                _safe_message_for_category("provider_error"),
                status_code=502,
            )
        return {
            "auth_token": token,
            "expires_at": data.get("expires_at") or data.get("expire_time") or expires_at,
        }

    def revoke_auth_token(self, interaction_id: str, auth_token: str) -> None:
        if not auth_token.startswith("auth_tokens/"):
            return
        token_id = auth_token.split("auth_tokens/", 1)[1]
        if not token_id:
            return
        try:
            response = self.client.delete(
                f"{self.base_url}/v1beta/interactions/{_bare_interaction_id(interaction_id)}/auth_tokens/{token_id}",
                headers=self._headers(),
            )
            if response.status_code >= 500:
                LOGGER.warning(
                    "live_provider operation=revoke_auth_token status=%s",
                    response.status_code,
                )
        except (httpx.HTTPError, LiveProviderError) as error:
            # Revocation is best-effort; the token still expires on its own.
            LOGGER.warning(
                "live_provider operation=revoke_auth_token category=cleanup_failed error_type=%s",
                type(error).__name__,
            )


__all__ = [
    "LiveProviderClient",
    "LiveProviderError",
    "GEMINI_API_BASE",
]
