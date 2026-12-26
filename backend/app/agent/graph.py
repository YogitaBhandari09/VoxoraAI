import json
import logging
import re
import time
from datetime import date
from pathlib import Path

from langgraph.graph import END, StateGraph
from sqlalchemy import select

from backend.app.agent.state import GraphState
from backend.app.database.db import SessionLocal
from backend.app.models.models import ConversationSession
from backend.app.services.gemini_service import GeminiService
from backend.app.services.rag_service import GeminiEmbeddingProvider, HotelKnowledgeIndex
from backend.app.services.reservation_service import create_reservation
from shared.gemini_runtime import gemini_error_category, safe_generation_error_message
from backend.app.core.config import (
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    MAX_GUEST_MESSAGES_PER_SESSION,
    RAG_TOP_K,
    RAG_USE_SEMANTIC,
)


LOGGER = logging.getLogger("resortvoice.graph")
HANDOFF_MESSAGE_EN = (
    "We've covered quite a few details. For further assistance or more specific requests, "
    "I'd recommend speaking directly with our receptionist at the front desk. "
    "They'll be happy to help you. If you'd like, you can also start a fresh conversation here."
)
HANDOFF_MESSAGE_HI = (
    "हम काफी जानकारी कवर कर चुके हैं। आगे की सहायता या किसी खास अनुरोध के लिए, "
    "मैं आपको फ्रंट डेस्क पर हमारे रिसेप्शनिस्ट से सीधे बात करने की सलाह दूंगा। "
    "वे आपकी मदद करके खुश होंगे। अगर आप चाहें, तो यहां एक नई बातचीत भी शुरू कर सकते हैं।"
)


def handoff_message(language: str) -> str:
    return HANDOFF_MESSAGE_HI if language == "hi" else HANDOFF_MESSAGE_EN


KNOWLEDGE_DIR = Path(__file__).resolve().parents[3] / "knowledge_base"
VECTOR_DIR = Path(__file__).resolve().parents[3] / "data" / "chroma"
embedding_provider = (
    GeminiEmbeddingProvider(GEMINI_API_KEY, GEMINI_EMBEDDING_MODEL)
    if GEMINI_API_KEY and RAG_USE_SEMANTIC else None
)
knowledge_index = HotelKnowledgeIndex(
    KNOWLEDGE_DIR,
    VECTOR_DIR,
    embedding_provider.embed if embedding_provider and embedding_provider.client else None,
)
if KNOWLEDGE_DIR.exists():
    knowledge_index.ensure_index(rebuild=False)
gemini = GeminiService()


def load_conversation(state: GraphState) -> GraphState:
    started = time.perf_counter()
    session_id = state["session_id"]
    with SessionLocal() as db:
        row = db.scalar(select(ConversationSession).where(ConversationSession.id == session_id))
        if row:
            saved = json.loads(row.state_json)
            state["guest_information"] = saved.get("guest_information", {})
            state["conversation_history"] = saved.get("conversation_history", [])
        else:
            db.add(ConversationSession(id=session_id, language=state["language"], state_json="{}"))
            db.commit()
            state["guest_information"] = {}
            state["conversation_history"] = []
    state["conversation_history"] = state["conversation_history"] + [
        {"role": "user", "content": state["message"]}
    ]
    guest_message_count = sum(
        1 for item in state["conversation_history"] if item.get("role") == "user"
    )
    state["guest_message_count"] = guest_message_count
    state["limit_reached"] = guest_message_count >= MAX_GUEST_MESSAGES_PER_SESSION
    LOGGER.info(
        "timing stage=graph_load_conversation turn_id=%s duration_ms=%d history_messages=%d guest_messages=%d limit_reached=%s",
        state.get("turn_id", "-"),
        round((time.perf_counter() - started) * 1000),
        len(state.get("conversation_history", [])),
        guest_message_count,
        str(state["limit_reached"]).lower(),
    )
    return state


def classify_intent(state: GraphState) -> GraphState:
    started = time.perf_counter()
    text = state["message"].lower().strip()
    guest_info = state.get("guest_information") or {}
    has_booking_context = bool(
        guest_info.get("check_in")
        or guest_info.get("check_out")
        or guest_info.get("room_category")
    )
    if re.search(r"^\s*(hi|hello|hey|namaste|नमस्ते)\s*[!.?।]*$", text, re.I):
        intent = "greeting"
    elif re.search(r"\b(?:cancel|cancelled|cancellation|रद्द)\b", text, re.I):
        intent = "cancel_reservation"
    elif re.search(r"\b(?:modify|change|update|reschedule|बदल)\b", text, re.I):
        intent = "modify_reservation"
    elif re.search(r"\b(?:confirm|reserve)\b", text, re.I) or (
        has_booking_context and re.search(r"\b(?:yes|yeah|yep|sure|ok|okay|haan|हाँ|जी|ठीक)\b", text, re.I)
    ):
        intent = "create_reservation"
    elif re.search(r"\b(?:human|staff|manager|complaint|person|agent|शिकायत|मैनेजर)\b", text, re.I):
        intent = "human_help"
    elif re.search(
        r"\b(?:availability|available|book|booking|reserve|room|rooms|suite|villa|kamra|कमरा|रूम|उपलब्ध|बुक)\b",
        text,
        re.I,
    ) and not re.search(
        r"\b(?:breakfast|pool|wifi|wi-fi|parking|included|policy|policies|rate|rates|price|prices|cost|check[- ]?in time|check[- ]?out time|pet|pets|smoking|amenities|restaurant|spa|gym|location|address|contact|phone|email)\b",
        text,
        re.I,
    ):
        intent = "availability"
    else:
        intent = "faq"
    state["current_intent"] = intent
    LOGGER.info(
        "timing stage=graph_classify_intent turn_id=%s intent=%s duration_ms=%d",
        state.get("turn_id", "-"),
        intent,
        round((time.perf_counter() - started) * 1000),
    )
    return state
def extract_guest_information(state: GraphState) -> GraphState:
    details = dict(state.get("guest_information") or {})
    text = state["message"]
    dates = re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", text)
    if dates:
        details["check_in"] = dates[0]
    if len(dates) > 1:
        details["check_out"] = dates[1]
    adult = re.search(r"\b(\d+)\s*(?:adult|adults|guest|guests|people)\b", text, re.I)
    if adult:
        details["adult_count"] = int(adult.group(1))
    child = re.search(r"\b(\d+)\s*(?:child|children|kids)\b", text, re.I)
    if child:
        details["child_count"] = int(child.group(1))
    email = re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", text)
    if email:
        details["email"] = email.group(0)
    phone = re.search(r"\b(?:\+91[- ]?)?\d{10}\b", text)
    if phone:
        details["contact_number"] = phone.group(0).replace(" ", "")
    name = re.search(r"\b(?:my name is|i am|this is)\s+([A-Za-z][A-Za-z .'-]{1,39})", text, re.I)
    if name:
        details["guest_name"] = name.group(1).strip().rstrip(".,")
    room = re.search(r"(Deluxe Garden|Premium Pool|Family Suite|Royal Villa)", text, re.I)
    if room:
        details["room_category"] = next(
            value for value in ("Deluxe Garden", "Premium Pool", "Family Suite", "Royal Villa")
            if value.lower() == room.group(1).lower()
        )
    state["guest_information"] = details
    return state


def retrieve_hotel_knowledge(state: GraphState) -> GraphState:
    started = time.perf_counter()
    state["retrieved_knowledge"] = knowledge_index.retrieve(state["message"], limit=RAG_TOP_K)
    LOGGER.info(
        "timing stage=graph_rag_retrieval turn_id=%s duration_ms=%d chunks=%d",
        state.get("turn_id", "-"),
        round((time.perf_counter() - started) * 1000),
        len(state.get("retrieved_knowledge") or []),
    )
    return state


def check_room_availability(state: GraphState) -> GraphState:
    started = time.perf_counter()
    details = state["guest_information"]
    results = []
    if details.get("check_in") and details.get("check_out"):
        from backend.app.services.reservation_service import check_availability
        with SessionLocal() as db:
            try:
                results = check_availability(
                    db,
                    date.fromisoformat(details["check_in"]),
                    date.fromisoformat(details["check_out"]),
                    int(details.get("adult_count", 1)) + int(details.get("child_count", 0)),
                    details.get("room_category"),
                )
            except ValueError as error:
                state["booking_status"] = str(error)
    state["availability_results"] = results
    LOGGER.info(
        "timing stage=graph_check_availability turn_id=%s duration_ms=%d results=%d",
        state.get("turn_id", "-"),
        round((time.perf_counter() - started) * 1000),
        len(results),
    )
    return state


def collect_missing_details(state: GraphState) -> GraphState:
    if state["current_intent"] not in {"availability", "create_reservation"}:
        state["missing_information"] = []
        return state
    details = state["guest_information"]
    missing = []
    for key in ("check_in", "check_out", "adult_count"):
        if not details.get(key):
            missing.append(key)
    if state["current_intent"] == "create_reservation":
        for key in ("guest_name", "contact_number", "room_category"):
            if not details.get(key):
                missing.append(key)
    state["missing_information"] = missing
    return state


def validate_reservation(state: GraphState) -> GraphState:
    details = state["guest_information"]
    if not details:
        state["booking_status"] = "needs_details"
        return state
    try:
        if details.get("check_in"):
            date.fromisoformat(details["check_in"])
        if details.get("check_out"):
            date.fromisoformat(details["check_out"])
        state["booking_status"] = "ready" if not state["missing_information"] else "needs_details"
    except ValueError:
        state["booking_status"] = "invalid_dates"
    return state


def create_reservation_node(state: GraphState) -> GraphState:
    details = state["guest_information"]
    text = state["message"].lower()
    if not re.search(r"\b(?:yes|confirm|proceed|sure|hãn|haan|हाँ|जी)\b", text, re.I):
        state["booking_status"] = "awaiting_confirmation"
        return state
    if state["missing_information"]:
        state["booking_status"] = "needs_details"
        return state
    payload = dict(details)
    payload["check_in"] = date.fromisoformat(details["check_in"])
    payload["check_out"] = date.fromisoformat(details["check_out"])
    payload["child_count"] = int(details.get("child_count", 0))
    with SessionLocal() as db:
        try:
            state["availability_results"] = [create_reservation(db, payload)]
            state["booking_status"] = "confirmed"
        except ValueError as error:
            state["booking_status"] = str(error)
    return state


def modify_reservation(state: GraphState) -> GraphState:
    state["booking_status"] = "human_help_required"
    return state


def cancel_reservation(state: GraphState) -> GraphState:
    state["booking_status"] = "human_help_required"
    return state


def _compact_history(state: GraphState, limit: int = 6) -> str:
    history = state.get("conversation_history") or []
    # Last message is the current user message; include a few prior turns for context.
    relevant = history[-(limit + 1):-1]
    lines = []
    for item in relevant:
        role = "Guest" if item.get("role") == "user" else "Receptionist"
        content = str(item.get("content", "")).strip().replace("\n", " ")
        if len(content) > 220:
            content = content[:217] + "..."
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def generate_response(state: GraphState) -> GraphState:
    started = time.perf_counter()
    missing = state.get("missing_information", [])
    if state.get("limit_reached"):
        response = handoff_message(state.get("language", "en"))
        state["final_response"] = response
        history = state.get("conversation_history") or []
        last = history[-1] if history else None
        if not (last and last.get("role") == "assistant" and last.get("content") == response):
            state["conversation_history"] = history + [{"role": "assistant", "content": response}]
        LOGGER.info(
            "timing stage=graph_generate_response turn_id=%s intent=handoff llm_prompt_built=false duration_ms=%d",
            state.get("turn_id", "-"),
            round((time.perf_counter() - started) * 1000),
        )
        return state
    if state["current_intent"] == "greeting":
        response = "Hello! Welcome to The Palm Grove Resort. How may I help you today?"
    elif state["current_intent"] == "human_help":
        response = "I am sorry. This request needs personal assistance. Please contact the resort front desk; I can help with routine questions meanwhile."
    elif state.get("booking_status") == "confirmed":
        booking = state["availability_results"][0]
        response = (
            f"Your simulated reservation is confirmed under reference {booking['booking_reference']}. "
            f"It is for {booking['room_category']} from {booking['check_in']} to {booking['check_out']}. "
            "No real hotel reservation has been made."
        )
    elif state["current_intent"] in {"availability", "create_reservation"} and missing:
        prompts = {
            "check_in": "What check-in date would you prefer?",
            "check_out": "What check-out date would you prefer?",
            "adult_count": "How many adults will stay?",
            "guest_name": "What name should I use for the reservation?",
            "contact_number": "Please share a contact number.",
            "room_category": "Which room category would you prefer: Deluxe Garden, Premium Pool, Family Suite, or Royal Villa?",
        }
        response = prompts[missing[0]]
    elif state.get("availability_results"):
        options = ", ".join(
            f"{item['room_category']} (INR {item['nightly_rate']:,} per night)"
            for item in state["availability_results"]
        )
        response = f"I found these available options: {options}. Which room would you prefer?"
    elif state.get("booking_status") == "awaiting_confirmation":
        details = state["guest_information"]
        response = (
            f"Please confirm this simulated booking for {details.get('room_category')} "
            f"from {details.get('check_in')} to {details.get('check_out')} for "
            f"{details.get('adult_count', 1)} guests. Reply 'yes' to confirm."
        )
    else:
        context_parts = []
        for item in (state.get("retrieved_knowledge") or [])[:3]:
            text = str(item.get("text", "")).strip()
            if len(text) > 900:
                text = text[:897] + "..."
            if text:
                context_parts.append(f"[{item.get('source', 'knowledge')}] {text}")
        context = "\n\n".join(context_parts) or "No hotel knowledge retrieved."
        history_lines = _compact_history(state, limit=4)
        prompt = (
            f"Language: {state.get('language', 'en')}\n"
            f"Hotel knowledge:\n{context}\n"
            f"Recent conversation:\n{history_lines or 'None'}\n"
            f"Guest message: {state['message']}\n"
            "Reply as the receptionist."
        )
        if state.get("stream_response"):
            state["gemini_prompt"] = prompt
            response = ""
        elif gemini.configured():
            try:
                response = gemini.generate(prompt)
            except Exception as error:
                category = gemini_error_category(error)
                LOGGER.warning(
                    "Gemini text generation failed turn_id=%s category=%s",
                    state.get("turn_id", "-"),
                    category,
                )
                response = safe_generation_error_message(category)
        else:
            response = state["retrieved_knowledge"][0]["text"] if state["retrieved_knowledge"] else (
                "I do not have that detail in the available hotel knowledge."
            )
    state["final_response"] = response
    if not state.get("stream_response") or response:
        state["conversation_history"] = state["conversation_history"] + [
            {"role": "assistant", "content": response}
        ]
    LOGGER.info(
        "timing stage=graph_generate_response turn_id=%s intent=%s llm_prompt_built=%s duration_ms=%d",
        state.get("turn_id", "-"),
        state.get("current_intent"),
        str(bool(state.get("gemini_prompt"))).lower(),
        round((time.perf_counter() - started) * 1000),
    )
    return state


def prepare_voice_response(state: GraphState) -> GraphState:
    return state


def route_intent(state: GraphState) -> str:
    intent = state["current_intent"]
    if intent == "modify_reservation":
        return "modify_reservation"
    if intent == "cancel_reservation":
        return "cancel_reservation"
    if intent == "create_reservation":
        return "collect_missing_details"
    if intent == "availability":
        return "check_room_availability"
    if intent == "faq":
        return "generate_response"
    return "generate_response"


def route_after_missing(state: GraphState) -> str:
    if state["missing_information"]:
        return "generate_response"
    if state["current_intent"] == "create_reservation":
        return "validate_reservation"
    return "generate_response"


def route_after_extract(state: GraphState) -> str:
    if state.get("limit_reached"):
        return "generate_response"
    intent = state["current_intent"]
    if intent == "faq":
        return "retrieve_hotel_knowledge"
    if intent == "availability":
        return "check_room_availability"
    if intent == "create_reservation":
        return "collect_missing_details"
    return "generate_response"


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("load_conversation", load_conversation)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("extract_guest_information", extract_guest_information)
    graph.add_node("retrieve_hotel_knowledge", retrieve_hotel_knowledge)
    graph.add_node("check_room_availability", check_room_availability)
    graph.add_node("collect_missing_details", collect_missing_details)
    graph.add_node("validate_reservation", validate_reservation)
    graph.add_node("create_reservation", create_reservation_node)
    graph.add_node("modify_reservation", modify_reservation)
    graph.add_node("cancel_reservation", cancel_reservation)
    graph.add_node("generate_response", generate_response)
    graph.add_node("prepare_voice_response", prepare_voice_response)

    graph.set_entry_point("load_conversation")
    graph.add_edge("load_conversation", "classify_intent")
    graph.add_edge("classify_intent", "extract_guest_information")
    graph.add_conditional_edges(
        "extract_guest_information",
        route_after_extract,
        {
            "retrieve_hotel_knowledge": "retrieve_hotel_knowledge",
            "check_room_availability": "check_room_availability",
            "collect_missing_details": "collect_missing_details",
            "generate_response": "generate_response",
        },
    )
    graph.add_conditional_edges(
        "retrieve_hotel_knowledge",
        route_intent,
        {
            "check_room_availability": "check_room_availability",
            "collect_missing_details": "collect_missing_details",
            "modify_reservation": "modify_reservation",
            "cancel_reservation": "cancel_reservation",
            "generate_response": "generate_response",
        },
    )
    graph.add_edge("check_room_availability", "collect_missing_details")
    graph.add_conditional_edges(
        "collect_missing_details",
        route_after_missing,
        {
            "generate_response": "generate_response",
            "validate_reservation": "validate_reservation",
        },
    )
    graph.add_edge("validate_reservation", "create_reservation")
    graph.add_edge("create_reservation", "generate_response")
    graph.add_edge("modify_reservation", "generate_response")
    graph.add_edge("cancel_reservation", "generate_response")
    graph.add_edge("generate_response", "prepare_voice_response")
    graph.add_edge("prepare_voice_response", END)
    return graph.compile()
