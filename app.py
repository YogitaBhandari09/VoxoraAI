import hashlib
import html
import json
import logging
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor

import streamlit as st

from config import GEMINI_API_KEY, load_hotel_profile
from database.db import get_enquiries, initialize_database
from services.gemini_service import GeminiService
from services.performance import log_turn_total
from services.receptionist import Receptionist
from services.voice_service import VoiceService

LOGGER = logging.getLogger(__name__)

st.set_page_config(
    page_title="ResortVoice AI",
    page_icon="🌴",
    layout="wide",
)

PROFILE = load_hotel_profile()
initialize_database()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Good afternoon! Welcome to The Palm Grove Resort. "
                "I am your virtual receptionist. How may I assist you today?"
            ),
        }
    ]
if "receptionist" not in st.session_state:
    st.session_state.receptionist = Receptionist(PROFILE, GeminiService())
if "processed_audio" not in st.session_state:
    st.session_state.processed_audio = set()
if "audio_notice" not in st.session_state:
    st.session_state.audio_notice = ""
if "tts_future" not in st.session_state:
    st.session_state.tts_future = None
if "tts_error" not in st.session_state:
    st.session_state.tts_error = False


@st.cache_resource
def get_tts_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="resortvoice-tts")


def synthesize_in_background(
    text: str,
    turn_id: str,
    turn_started_at: float,
) -> dict[str, object]:
    try:
        audio = VoiceService().synthesize(text, turn_id=turn_id)
    except Exception as error:
        LOGGER.warning(
            "voice generation unavailable turn_id=%s error_type=%s",
            turn_id,
            type(error).__name__,
        )
        log_turn_total(turn_id, turn_started_at, "speech_failed")
        return {"audio": None, "failed": True}

    log_turn_total(turn_id, turn_started_at, "complete")
    return {"audio": audio, "failed": audio is None}


def queue_speech(text: str, turn_id: str, turn_started_at: float) -> None:
    st.session_state.tts_future = get_tts_executor().submit(
        synthesize_in_background,
        text,
        turn_id,
        turn_started_at,
    )
    st.session_state.tts_error = False
    st.session_state.pop("latest_audio", None)
    st.session_state.pop("voice_error", None)


@st.fragment(run_every="0.5s")
def render_speech_output() -> None:
    future: Future | None = st.session_state.get("tts_future")
    if future is not None and not future.done():
        st.info("Generating spoken response...")
        return

    if future is not None:
        try:
            result = future.result()
            audio = result["audio"]
            st.session_state.tts_error = bool(result["failed"])
            if audio:
                st.session_state.latest_audio = audio
        except Exception as error:
            st.session_state.tts_error = True
            LOGGER.warning("speech result unavailable error_type=%s", type(error).__name__)
        st.session_state.tts_future = None

    if st.session_state.get("latest_audio"):
        st.markdown("### Spoken response")
        st.audio(st.session_state.latest_audio, format="audio/wav")
    elif st.session_state.get("tts_error"):
        st.caption("Voice playback is unavailable, but the text response is ready.")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :html, body, [class*="css"] { font-family: "Segoe UI", sans-serif; }
        .stApp { background: linear-gradient(180deg,#f7f4ed 0%,#eef5f1 100%); }
        .brand-bar { border-radius:18px; padding:24px 28px; color:white;
          background:linear-gradient(120deg,#174b43,#3e7c68); box-shadow:0 10px 30px rgba(23,75,67,.12); }
        .brand-bar h1 { margin:0; font-size:34px; letter-spacing:.2px; }
        .brand-bar p { margin:6px 0 0; opacity:.92; }
        .chat-card { background:white; border:1px solid #e4ebe7; border-radius:16px; padding:18px; }
        .suggestion { width:100%; }
        [data-testid="stChatMessage"] { border-radius:14px; border:1px solid #edf0ee; }
        .status-pill { display:inline-block; border-radius:999px; background:#fff4d6; color:#745400;
          padding:5px 10px; font-size:12px; font-weight:700; }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_styles()


def render_header() -> None:
    st.markdown(
        f"""
        <div class="brand-bar">
          <h1>🌴 ResortVoice AI</h1>
          <p>{html.escape(PROFILE['hotel_name'])} · {html.escape(PROFILE['location'])}</p>
          <span class="status-pill">Fictional demonstration hotel</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def send_message(message: str) -> None:
    message = message.strip()
    if not message:
        return
    turn_id = uuid.uuid4().hex
    turn_started_at = time.perf_counter()
    st.session_state.messages.append({"role": "user", "content": message})
    receptionist = st.session_state.receptionist
    with st.status("Preparing your text reply...", expanded=False) as status:
        response = receptionist.process_text(
            message,
            st.session_state.messages[:-1],
            turn_id=turn_id,
        )
        status.update(label="Text reply ready. Generating voice in the background...", state="complete")
    st.session_state.messages.append({"role": "assistant", "content": response})
    queue_speech(response, turn_id, turn_started_at)


render_header()

tab_chat, tab_admin = st.tabs(["Guest Reception", "Demo Enquiries"])

with tab_chat:
    left, right = st.columns([2.15, 0.85], gap="large")

    with right:
        if not GEMINI_API_KEY or GEMINI_API_KEY == "YOUR_API_KEY":
            st.warning("Gemini key not loaded. Add it to `.env` or Streamlit Secrets to enable AI and voice.")

        st.markdown("### Suggested questions")
        suggestions = [
            "What are your room prices?",
            "Do you have a swimming pool?",
            "What time is check-in?",
            "I want to book a family room.",
            "Do you provide breakfast?",
            "Can I check availability for two nights?",
        ]
        for suggestion in suggestions:
            if st.button(suggestion, key=f"q_{hashlib.sha256(suggestion.encode()).hexdigest()[:12]}",
                         use_container_width=True):
                send_message(suggestion)
                st.rerun()

        st.markdown("### Controls")
        if st.button("Reset conversation", use_container_width=True):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": (
                        "Good afternoon! Welcome to The Palm Grove Resort. "
                        "I am your virtual receptionist. How may I assist you today?"
                    ),
                }
            ]
            st.session_state.receptionist.reset()
            st.session_state.processed_audio.clear()
            future = st.session_state.get("tts_future")
            if future is not None:
                future.cancel()
            st.session_state.tts_future = None
            st.session_state.tts_error = False
            st.session_state.pop("latest_audio", None)
            st.session_state.pop("voice_error", None)
            st.rerun()

    with left:
        st.markdown('<div class="chat-card">', unsafe_allow_html=True)
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### Speak to the receptionist")
        recording = st.audio_input(
            "Record a short guest request",
        )
        if recording is not None:
            wav_bytes = recording.getvalue()
            digest = hashlib.sha256(wav_bytes).hexdigest()
            if digest not in st.session_state.processed_audio:
                if len(wav_bytes) > 8 * 1024 * 1024:
                    st.warning("Please record a shorter audio clip under 8 MB.")
                else:
                    st.session_state.processed_audio.add(digest)
                    turn_id = uuid.uuid4().hex
                    turn_started_at = time.perf_counter()
                    with st.status("Transcribing your recording...", expanded=False) as status:
                        try:
                            extracted = GeminiService().transcribe_and_extract(
                                wav_bytes,
                                PROFILE,
                                st.session_state.messages,
                                turn_id=turn_id,
                            )
                            transcript = str(extracted.get("transcript") or "").strip()
                            if not transcript:
                                log_turn_total(turn_id, turn_started_at, "empty_transcript")
                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": "I could not hear a clear request. Please try again or type your question.",
                                })
                            else:
                                status.update(label="Generating your text reply...", state="running")
                                st.session_state.messages.append({
                                    "role": "user",
                                    "content": transcript,
                                })
                                receptionist = st.session_state.receptionist
                                if isinstance(extracted.get("details"), dict):
                                    receptionist.merge_details(extracted["details"])
                                response = receptionist.process_text(
                                    transcript,
                                    st.session_state.messages[:-1],
                                    turn_id=turn_id,
                                )
                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": response,
                                })
                                status.update(
                                    label="Text reply ready. Generating voice in the background...",
                                    state="complete",
                                )
                                queue_speech(response, turn_id, turn_started_at)
                        except Exception as error:
                            log_turn_total(turn_id, turn_started_at, "failed")
                            LOGGER.warning(
                                "audio turn unavailable turn_id=%s error_type=%s",
                                turn_id,
                                type(error).__name__,
                            )
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": (
                                    "I could not process that recording. "
                                    "Please try again or type your question. "
                                    f"{PROFILE['contact']['human_assistance']}"
                                ),
                            })
                    st.rerun()

        render_speech_output()

        typed_message = st.chat_input("Type your question or booking details")
        if typed_message:
            send_message(typed_message)
            st.rerun()

with tab_admin:
    st.markdown("## Demo Booking Enquiries")
    st.caption("These are enquiries only — not confirmed reservations.")
    enquiries = get_enquiries()
    if not enquiries:
        st.info("No enquiries have been saved yet.")
    else:
        display_rows = []
        for enquiry in enquiries:
            display_rows.append({
                "ID": enquiry["id"],
                "Created": enquiry["created_at"],
                "Guest": enquiry["guest_name"],
                "Contact": enquiry["contact_number"],
                "Email": enquiry["email"] or "-",
                "Dates": f"{enquiry['check_in']} to {enquiry['check_out']}",
                "Guests": f"{enquiry['adult_count']} adults / {enquiry['child_count']} children",
                "Room": enquiry["room_type"],
                "Estimate (INR)": enquiry["estimated_amount"] or 0,
                "Status": enquiry["status"],
            })
        st.dataframe(display_rows, use_container_width=True, hide_index=True)
