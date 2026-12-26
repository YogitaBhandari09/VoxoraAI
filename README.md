# VoxoraAI

I built VoxoraAI as a student project to explore how a real-time AI hotel receptionist could work for a small property. Instead of making a guest click through pages for common questions, they can type or speak and get a short, polite answer.

The fictional hotel is **The Palm Grove Resort**. All rooms, prices, policies, and reservations in the app are demo data only.

## Live demo

- Frontend (Vercel): https://voxora-ai-theta.vercel.app/
- Backend (Render): https://voxoraai.onrender.com
- Source code: https://github.com/YogitaBhandari09/VoxoraAI

## Why I built this

I wanted to build something more practical than a basic chatbot. A receptionist has to answer hotel FAQs, check real availability, collect booking details, confirm before saving anything, and speak naturally in more than one language. I also wanted to learn how to put a React frontend, FastAPI backend, LangGraph workflow, RAG retrieval, a SQL database, and a live voice protocol together without making the model guess facts.

## What I implemented

- **Text chat (English and Hindi):** streaming NDJSON responses, separate error events, and retry support. Text-only messages default to no TTS and never call audio transcription.
- **Classic recorded voice (kept working):** browser `MediaRecorder` upload, server transcription, LangGraph response, and Gemini TTS playback when voice mode is enabled. This stays available when Gemini Live is off or fails.
- **Gemini Live voice (opt-in behind `LIVE_VOICE_ENABLED`):** browser WebRTC audio directly to Gemini Live, native spoken responses, VAD/turn status, live transcripts, and barge-in interruption that immediately stops playback.
- **Hotel knowledge with RAG:** facts come from `knowledge_base/` files through lexical retrieval by default, with optional Chroma semantic retrieval using Gemini embeddings (`RAG_USE_SEMANTIC=true`).
- **Deterministic room availability and simulated reservations:** Python/SQL logic checks dates and inventory; reservations are only saved after explicit guest confirmation. Bookings are clearly marked as simulated.
- **Reservation lookup, modification, and cancellation tools:** require booking reference + contact number identity checks and explicit confirmation before committing.
- **LangGraph orchestration:** an explicit state graph for text/classic voice, plus a small LLM-free LangGraph tool subgraph for Live function calls so ordinary conversation is not sent through the graph on every audio chunk.
- **Safe live tool execution:** the browser receives only an interaction-scoped ephemeral token; every tool call goes through FastAPI with origin, call-token, argument validation, idempotency, and call limits.
- **Full conversation history:** history is persisted in the database; the live system instruction includes only a compact recent excerpt for continuity.
- **Timing instrumentation:** `call_id`/`turn_id` metadata-only logs for request, LangGraph, RAG, DB, Gemini first token, tool duration, and (when enabled) TTS. No audio, transcripts, guest details, or secrets are logged.

## Tech stack

**Frontend**
- React + TypeScript + Vite
- `@google/genai` 3.11.0 (`GoogleGenAI`, `InteractionWebRTCTransport`) for Gemini Live WebRTC
- Browser `getUserMedia` with echo cancellation, noise suppression and auto gain control
- Classic path: `MediaRecorder` → WAV upload → streamed NDJSON + audio playback

**Backend**
- Python 3.10.10, FastAPI, Uvicorn
- LangGraph
- SQLAlchemy + Pydantic + `httpx`
- `google-genai` 2.33.0 (classic text/transcription/TTS)

**AI and data**
- `gemini-live-1` for Live voice (native audio, barge-in, function calling)
- Configured classic models from `backend/app/core/config.py` (unchanged): `gemini-3.5-flash-lite` for text/audio and `gemini-3.8-flash-lite-tts` for classic TTS
- ChromaDB/persistent local vector index (optional semantic RAG)
- SQLite locally; Neon PostgreSQL via `DATABASE_URL` in deployment

## Architecture

```mermaid
flowchart LR
    Guest[Guest speaks or types] --> React[React + Vite frontend]
    React -->|WebRTC audio + events DataChannel| Live[Gemini Live API - gemini-live-1]
    Live -->|Native audio + transcripts + function_call| React
    React -->|Ephemeral auth token only| FastAPI[FastAPI backend]
    FastAPI -->|Create interaction + mint token| Live
    FastAPI --> ToolGraph[LangGraph live tool subgraph]
    React -->|Text / classic voice| FastAPI
    FastAPI --> TextGraph[LangGraph receptionist graph]
    ToolGraph --> RAG[Hotel knowledge retrieval]
    TextGraph --> RAG
    RAG --> KB[knowledge_base files / ChromaDB]
    ToolGraph --> Services[Availability + reservation services]
    TextGraph --> Services
    Services --> DB[(SQLite local / Neon PostgreSQL)]
    TextGraph --> ClassicGemini[Gemini text / transcription / TTS]
```

### Gemini Live call flow

```mermaid
sequenceDiagram
    participant Guest
    participant React
    participant FastAPI
    participant Gemini as Gemini Live (gemini-live-1)
    participant Graph as LangGraph tool subgraph
    participant DB as RAG / PostgreSQL
    Guest->>React: Tap Start live call
    React->>FastAPI: POST /api/live/calls (session_id, language)
    FastAPI->>Gemini: POST /v1beta/interactions (store: false, tools, system instruction)
    Gemini-->>FastAPI: interaction id
    FastAPI->>Gemini: POST /v1beta/interactions/{id}/auth_tokens
    Gemini-->>FastAPI: ephemeral auth_token + expires_at
    FastAPI-->>React: call_id, call_token, interaction_id, auth_token (memory only)
    React->>Gemini: WebRTC connect with InteractionWebRTCTransport + ephemeral token
    React->>Gemini: Continuous microphone audio (RTP)
    Gemini-->>React: output.audio.start/append/stop + transcripts
    Gemini-->>React: function_call (call_id, name, arguments)
    React->>FastAPI: POST /api/live/calls/{call_id}/tools/{name} (X-Call-Token)
    FastAPI->>Graph: Validate args + run deterministic tool
    Graph->>DB: Retrieve hotel knowledge or query availability/reservations
    DB-->>Graph: Verified result
    Graph-->>FastAPI: Safe tool result
    FastAPI-->>React: result + is_error
    React->>Gemini: function_result via events DataChannel
    Gemini-->>React: Native spoken answer (or output.interrupted on barge-in)
    React->>React: Immediately pause playback on interruption
    Guest->>React: Tap End live call
    React->>FastAPI: POST /api/live/calls/{call_id}/end
```

### Text and classic voice flow

```mermaid
sequenceDiagram
    participant Guest
    participant React
    participant FastAPI
    participant LangGraph
    participant Gemini
    Guest->>React: Type text (or record classic microphone audio)
    React->>FastAPI: POST /api/conversations/message/stream (voice_mode: false by default)
    opt Classic voice only
        FastAPI->>Gemini: Transcribe audio (separate operation)
    end
    FastAPI->>LangGraph: Invoke receptionist graph
    LangGraph->>LangGraph: Load state, classify intent, extract details, RAG / DB
    LangGraph-->>FastAPI: final_response or streaming prompt
    FastAPI->>Gemini: Generate stream (only when LLM response is needed)
    FastAPI-->>React: NDJSON text / audio_error / audio / error / done
    opt voice_mode true only
        FastAPI->>Gemini: Synthesize TTS chunks
    end
    FastAPI->>FastAPI: Save state snapshot
```

### LangGraph text workflow

```mermaid
flowchart TD
    Start[load_conversation] --> Intent[classify_intent]
    Intent --> Extract[extract_guest_information]
    Extract --> Route{Intent / limit reached?}
    Route -->|Conversation limit reached| Response[generate_response - handoff]
    Route -->|FAQ| Retrieve[retrieve_hotel_knowledge - RAG]
    Route -->|Availability| Availability[check_room_availability - DB]
    Route -->|Booking| Missing[collect_missing_details]
    Retrieve --> Response
    Availability --> Missing
    Missing -->|Details missing| Response
    Missing -->|Ready to confirm| Validate[validate_reservation]
    Validate --> Create[create_reservation - simulated]
    Create --> Response
    Response --> Voice[prepare_voice_response]
    Voice --> End[END]
```

### RAG retrieval

```mermaid
flowchart LR
    Knowledge[Markdown/JSON files in knowledge_base] --> Load[Load and chunk documents]
    Load --> Lexical[Lexical overlap scoring - default]
    Load --> Semantic[Optional Gemini embeddings + Chroma]
    Question[Guest question or Live tool query] --> Retrieve[Retrieve top matching chunks]
    Lexical --> Retrieve
    Semantic --> Retrieve
    Retrieve --> Context[Verified context passed to prompt or tool result]
```

## Why Gemini Live and WebRTC

I chose `gemini-live-1` because it is the stable, multilingual Live model with native audio, VAD/barge-in, function calling, and a free tier. I compared it with `gemini-live-duplex-1`, which is English-focused and v1beta, so it is not a good fit for English + Hindi.

The browser uses WebRTC with an `"events"` DataChannel. Audio travels as RTP media tracks instead of uploading recorded clips, which avoids the old transcription → text generation → TTS chain. FastAPI creates the interaction and mints a short-lived `auth_tokens/...` credential; the browser connects directly to Google with that token. The permanent `GEMINI_API_KEY` never reaches the browser, localStorage, or frontend environment variables. The Live interaction uses `store: false`, and every tool request is validated server-side.

On the backend I use the documented v1beta REST flow (`httpx`) for interaction creation and token minting. The installed Python SDK (`google-genai` 2.33.0) does not expose typed Live Interactions methods, and newer Python SDK releases that do require Python 3.11+, while this project runs Python 3.10.10. On the frontend I pinned `@google/genai@3.11.0` (Node >= 22) for `InteractionWebRTCTransport` and `interactions.connect`.

## Live tool behavior and security

- Live tools cover hotel info (check-in/out, facilities, dining, location/directions, policies, services), room availability, simulated reservation prepare/confirm, reservation lookup/modify/cancel with identity checks, and honest human-assistance wording.
- Every Live tool call is bound to `call_id`, `session_id`, and a single-use `call_token` hash; unknown tools or arguments are rejected.
- Confirmation nonces (`conf_...`) expire and are consumed only after the committed action. Destructive actions require `guest_confirmed: true`.
- Tool results are idempotent per `tool_call_id`, with conflict detection.
- Origin allowlist, one active Live call per session, global active call cap, max duration, token expiry, tool-call cap, and reconnect cap protect the backend.
- Telemetry sent from the browser is restricted to an allowlist of event names and numeric/status fields—never audio, transcripts, guest details, or tokens.

## Local setup

### 1. Python environment

```powershell
cd "D:\Projects(Major)\VoxoraAI"
py -3.10 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Environment variables

Create `.env` from `.env.example`. Existing classic settings stay as they are; Live settings are opt-in:

```env
GEMINI_API_KEY=your_key_here
GEMINI_TEXT_MODEL=gemini-3.5-flash-lite
GEMINI_AUDIO_MODEL=gemini-3.5-flash-lite
GEMINI_TTS_MODEL=gemini-3.8-flash-lite-tts
GEMINI_TTS_VOICE=Kore
GEMINI_REQUEST_TIMEOUT_MS=30000
GEMINI_MAX_ATTEMPTS=2

# Opt-in only after verifying gemini-live-1 is enabled for your Google project
LIVE_VOICE_ENABLED=false
GEMINI_LIVE_MODEL=gemini-live-1
GEMINI_LIVE_VOICE=Kore
GEMINI_LIVE_THINKING_LEVEL=minimal
LIVE_TOKEN_TTL_SECONDS=1800
LIVE_MAX_CALL_SECONDS=3600
LIVE_MAX_ACTIVE_CALLS=20
LIVE_MAX_TOOL_CALLS=80
LIVE_MAX_TRANSCRIPT_ENTRIES=400
LIVE_MAX_RECONNECTS=20
LIVE_CONFIRMATION_TTL_SECONDS=300
LIVE_HISTORY_MESSAGES=10
LIVE_REQUEST_TIMEOUT_SECONDS=20
LIVE_ALLOWED_ORIGINS=http://localhost:5173,https://voxora-ai-theta.vercel.app
```

For the frontend, create `frontend/.env` when running locally:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Do not commit API keys or secrets. Do not put `GEMINI_API_KEY` in any `VITE_*` variable.

### 3. Run backend and frontend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd "D:\Projects(Major)\VoxoraAI\frontend"
npm install
npm run dev
```

Node 22+ is required by `@google/genai` 3.11.0. The Vercel frontend and Render backend need CORS/origin alignment (`FRONTEND_URL` and `LIVE_ALLOWED_ORIGINS`); WebRTC does not require a custom TURN server for typical hotel demos, but restrictive networks may block peer connections.

## How to test the new voice experience

1. Keep `LIVE_VOICE_ENABLED=false` initially and confirm text chat and classic recorded voice still work.
2. Verify `gemini-live-1` is enabled and available in your Google AI Studio project (free tier or paid tier) and that `GEMINI_API_KEY` is set on the Render backend.
3. Set `LIVE_VOICE_ENABLED=true` on the backend and restart it. Check `GET /api/live/status` returns `enabled: true` and `provider_configured: true`.
4. Open the frontend over HTTPS (or `localhost`), allow microphone access, and tap **Start live call**.
5. Speak a hotel question, interrupt the response mid-sentence, ask for availability, and test reservation confirmation with explicit "yes".
6. If setup fails, use the displayed error, switch back to classic microphone/text, and set `LIVE_VOICE_ENABLED=false` until the Google project/quota is ready.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
cd frontend
npm test
npm run build
```

Automated tests use mocked Gemini/WebRTC providers and do not consume API quota. `backend/scripts/live_mock_benchmark.py` produces a clearly labeled local mocked benchmark (not a real provider benchmark).

## API endpoints

- `GET /api/health`
- `POST /api/conversations/start`
- `POST /api/conversations/message`
- `POST /api/conversations/message/stream`
- `POST /api/conversations/audio`
- `POST /api/conversations/audio/stream`
- `GET /api/conversations/{session_id}`
- `POST /api/reservations`, `/lookup`, `/modify`, `/cancel`, `GET /api/reservations`
- `POST /api/speech/synthesize`
- `GET /api/live/status`
- `POST /api/live/calls`
- `POST /api/live/calls/{call_id}/tools/{tool_name}`
- `POST /api/live/calls/{call_id}/transcripts`
- `POST /api/live/calls/{call_id}/telemetry`
- `POST /api/live/calls/{call_id}/reconnect-token`
- `POST /api/live/calls/{call_id}/end`

## Cost and quota notes

`gemini-live-1` has a Free tier (data may be used to improve Google products) and a Paid tier. Published Paid-tier rates include audio input around $3.00/1M tokens (~$0.005/min) and audio output around $12.00/1M tokens (~$0.018/min); exact Free-tier numeric rate limits were not verified against a live project and can change. This project adds no paid infrastructure. Speech transcription quota exhaustion in the classic pipeline is separate from text chat and does not block text-only messages.

## Limitations

- Real-time Live voice is **not verified** until it is tested with a real Google API key and enabled model; automated tests are mocked only.
- Fixed-origin WebRTC may be restricted by some corporate networks or browsers.
- Long calls and reconnects are capped; `interaction.requires_reconnection` is handled by refreshing the token and reconnecting to the same interaction while keeping the microphone stream alive.
- Classic conversations still use the existing 10-guest-message handoff; Live calls use compact history and do not add an artificial 10-message handoff.
- This is a demo: no real hotel PMS, payments, SMS/email, avatars, video, multi-agent loops, or long-term memory.
- RAG answers are limited to `knowledge_base/` content. Room availability and reservations use the demo database, never a real property system.

## Notes

- I kept API keys out of the repository and out of the browser.
- The live demo link above is the Vercel frontend URL for this project.
- For local runs, `VITE_API_URL` must point at your FastAPI backend.
