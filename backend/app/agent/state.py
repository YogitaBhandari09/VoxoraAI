from typing import Any, Literal, TypedDict


class GraphState(TypedDict, total=False):
    session_id: str
    turn_id: str
    message: str
    language: Literal["en", "hi"]
    conversation_history: list[dict[str, str]]
    guest_information: dict[str, Any]
    current_intent: str
    missing_information: list[str]
    retrieved_knowledge: list[dict[str, str]]
    availability_results: list[dict[str, Any]]
    booking_status: str
    final_response: str
    gemini_prompt: str
    stream_response: bool
    limit_reached: bool
    guest_message_count: int
