# VoxoraAI

I built VoxoraAI as a student project to explore how a voice-based AI receptionist could work for a small hotel setting. The idea was simple: instead of making a guest click through many pages for common questions, let them ask by text or voice and get a clear answer.

This project uses a fictional property called **The Palm Grove Resort**. The rooms, prices, bookings, and contact details in the app are demo data only.

## Live demo

- Live app (Vercel): https://voxora-ai-theta.vercel.app
- Source code: https://github.com/YogitaBhandari09/VoxoraAI

## Why I built this

I wanted to build something more practical than a basic chatbot. A hotel receptionist has to answer FAQs, check availability, collect booking details, and respond politely. I also wanted to learn how to connect a real frontend, backend, database, retrieval logic, and voice features in one project.

## What the project does

VoxoraAI can:

- Start a receptionist conversation in English or Hindi.
- Answer hotel questions using a local knowledge base (RAG).
- Check room availability using deterministic database/service logic.
- Collect booking details step by step.
- Create a **simulated** reservation only after the guest clearly confirms.
- Look up, modify, or cancel a simulated reservation through the API (with the required contact/reference checks).
- Accept microphone input, transcribe it, generate a reply, and return spoken audio when voice mode is on.
- Stream text responses so the UI can show the answer as it is generated.
- Suggest speaking with a front-desk receptionist when a conversation gets too long for this demo.

## Main features

- **Text chat:** React chat interface with streaming responses.
- **Voice mode:** browser microphone recording, server-side transcription, and Gemini TTS playback.
- **Hotel knowledge (RAG):** hotel information is loaded from files in `knowledge_base/`.
- **LangGraph workflow:** the backend uses a LangGraph state graph to load state, classify intent, extract details, retrieve knowledge, check availability, and generate the final response.
- **Reservation flow:** availability and reservation actions are handled by Python/SQL logic, not by model guesses.
- **Safe demo behavior:** bookings are clearly treated as simulated reservations.
- **Conversation limit:** to keep the demo fast and focused, a session is limited to a small number of guest messages (default 10). After that, the assistant politely suggests contacting the front desk receptionist and the user can start a fresh conversation.

## Tech stack

**Frontend**
- React + TypeScript
- Vite
- Browser MediaRecorder / audio playback

**Backend**
- Python 3.10
- FastAPI
- LangGraph
- SQLAlchemy
- Pydantic

**AI / voice**
- Google GenAI Python SDK (`google-genai`)
- Gemini text/audio model (configured as `gemini-3.5-flash-lite` by default in config)
- Gemini TTS model (`gemini-2.5-flash-preview-tts` by default in config)

**Data**
- SQLite by default for local development
- PostgreSQL supported through `DATABASE_URL`
- ChromaDB/persistent local vector index support (optional semantic mode)

## Architecture

```mermaid
flowchart LR
    Guest[Guest text or microphone] --> React[React + Vite frontend]
    React --> API[FastAPI backend]
    API --> Graph[LangGraph receptionist graph]
    Graph --> RAG[Hotel knowledge retrieval]
    Graph --> Tools[Reservation and availability logic]
    RAG --> KB[knowledge_base files / local index]
    Graph --> Gemini[Gemini text / audio / TTS]
    Tools --> DB[(SQLite local / PostgreSQL)]
```

## LangGraph flow

```mermaid
flowchart TD
    Start[load_conversation] --> Intent[classify_intent]
    Intent --> Extract[extract_guest_information]
    Extract --> Route{Intent / limit reached?}
    Route -->|Conversation limit reached| Response[generate_response - handoff message]
    Route -->|FAQ| Retrieve[retrieve_hotel_knowledge]
    Route -->|Availability| Availability[check_room_availability]
    Route -->|Booking| Missing[collect_missing_details]
    Retrieve --> Response
    Availability --> Missing
    Missing -->|Details missing| Response
    Missing -->|Ready to confirm| Validate[validate_reservation]
    Validate --> Create[create_reservation]
    Create --> Response
    Response --> Voice[prepare_voice_response]
    Voice --> End[END]
```

## Voice processing

```mermaid
sequenceDiagram
    participant Guest
    participant React
    participant FastAPI
    participant Gemini
    participant LangGraph
    Guest->>React: Record microphone audio
    React->>FastAPI: POST /api/conversations/audio/stream
    FastAPI->>Gemini: Transcribe audio
    Gemini-->>FastAPI: Transcript
    FastAPI->>LangGraph: Run conversation graph
    LangGraph-->>FastAPI: Final response / stream prompt
    FastAPI-->>React: NDJSON transcript/text/error/done events
    FastAPI->>Gemini: Generate TTS for response chunks
    Gemini-->>FastAPI: Audio chunks
    FastAPI-->>React: NDJSON audio events
    React->>Guest: Show text and play audio
```

## RAG retrieval

```mermaid
flowchart LR
    Knowledge[Markdown/JSON files in knowledge_base] --> Load[Load and chunk documents]
    Load --> Lexical[Lexical overlap scoring]
    Load --> Semantic[Optional Gemini embeddings + Chroma]
    Question[Guest question] --> Retrieve[Retrieve top matching chunks]
    Lexical --> Retrieve
    Semantic --> Retrieve
    Retrieve --> Context[Context passed to response prompt]
    Context --> Graph[LangGraph response generation]
```

## How LangGraph and RAG are used

I used LangGraph to keep the conversation flow explicit. Instead of putting every decision inside one prompt, the graph handles steps like loading conversation state, classifying intent, extracting guest details, retrieving hotel knowledge, checking availability, and deciding the final response.

For RAG, I keep hotel information in local files under `knowledge_base/`. The backend loads those files, splits them into chunks, and retrieves relevant chunks for a question. By default, retrieval works with lexical matching. There is also optional semantic retrieval using Gemini embeddings and a persistent Chroma collection when `RAG_USE_SEMANTIC=true` and the required setup is available.

## How Gemini is used

Gemini is used in three places:

1. **Text generation** for FAQ-style responses when the graph needs an LLM response.
2. **Audio transcription** for microphone input.
3. **Text-to-speech** for spoken receptionist replies.

I kept the reservation and availability decisions deterministic in Python/SQL so the model does not invent prices, room availability, or booking confirmations.

## Database and backend/frontend details

- The FastAPI backend exposes conversation, reservation, and speech endpoints.
- SQLAlchemy models store room categories, guests, reservations, and conversation session state.
- Session state stores guest details and conversation history so the assistant can continue a conversation.
- For this demo, I keep the prompt context small (recent turns) and cap guest-message length per session so responses stay fast.
- The frontend is a React app that talks to the backend using `VITE_API_URL`.
- Audio is recorded in the browser, converted to WAV for upload, sent to the backend, and then the UI receives transcript/text/audio events over NDJSON streaming.

## Project structure

```text
VoxoraAI/
├── backend/
│   └── app/
│       ├── agent/          # LangGraph state, prompts, graph
│       ├── core/           # config
│       ├── database/       # DB engine/session
│       ├── models/         # SQLAlchemy models
│       ├── schemas/        # API schemas
│       ├── services/       # Gemini, RAG, reservations, audio, rate limit
│       └── main.py         # FastAPI app
├── frontend/               # React + Vite app
├── knowledge_base/         # hotel FAQ/policy/room data
├── shared/                 # Gemini runtime helpers
├── scripts/                # local checks/benchmarks
├── tests/                  # backend tests
└── README.md
```

## Local setup

### 1. Clone and create a Python environment

```powershell
cd "D:\Projects(Major)\VoxoraAI"
py -3.10 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Configure environment variables

Create a `.env` file in the project root (you can start from `.env.example`).

```env
GEMINI_API_KEY=your_key_here
GEMINI_TEXT_MODEL=gemini-3.5-flash-lite
GEMINI_AUDIO_MODEL=gemini-3.5-flash-lite
GEMINI_TTS_MODEL=gemini-2.5-flash-preview-tts
GEMINI_TTS_VOICE=Kore
GEMINI_REQUEST_TIMEOUT_MS=30000
GEMINI_MAX_ATTEMPTS=2
```

The values above match the defaults used by the code/config. The included `.env.example` may contain a different TTS model value; if you use it, make sure the model name is one your Gemini account has access to.

Optional backend settings (see `backend/app/core/config.py`):

```env
DATABASE_URL=sqlite:///./data/resortvoice.db
FRONTEND_URL=http://localhost:5173
ENVIRONMENT=development
RAG_USE_SEMANTIC=false
RAG_TOP_K=3
MAX_GUEST_MESSAGES_PER_SESSION=10
RATE_LIMIT_PER_MINUTE=60
AUDIO_RATE_LIMIT_PER_MINUTE=20
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

For the frontend, create `frontend/.env` if needed:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Do not commit real API keys or secrets.

### 3. Run the backend

```powershell
cd "D:\Projects(Major)\VoxoraAI"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

### 4. Run the frontend

```powershell
cd "D:\Projects(Major)\VoxoraAI\frontend"
npm install
npm run dev
```

Open the local Vite URL shown in the terminal (usually `http://localhost:5173`).

## Running tests

Backend:

```powershell
cd "D:\Projects(Major)\VoxoraAI"
.\.venv\Scripts\python.exe -m pytest -q
```

Frontend:

```powershell
cd "D:\Projects(Major)\VoxoraAI\frontend"
npm test
npm run build
```

## API endpoints (current)

- `GET /api/health`
- `POST /api/conversations/start`
- `POST /api/conversations/message`
- `POST /api/conversations/message/stream`
- `POST /api/conversations/audio`
- `POST /api/conversations/audio/stream`
- `GET /api/conversations/{session_id}`
- `POST /api/reservations`
- `POST /api/reservations/lookup`
- `POST /api/reservations/modify`
- `POST /api/reservations/cancel`
- `GET /api/reservations`
- `POST /api/speech/synthesize`

## Demo limitations

- This is a demo project, not a production hotel system.
- The hotel data and reservations are simulated.
- The app does not connect to a real property management system, payment system, SMS, or email service.
- Voice quality depends on browser microphone support, network conditions, and Gemini API availability.
- I limited conversations to a small number of guest messages (default 10) to keep latency and token usage under control. After that limit, the assistant suggests contacting the front desk receptionist and the user can start a fresh conversation.
- RAG answers are limited to the information available in the local `knowledge_base` files.
- Local SQLite is fine for development; a real deployment should use a managed database.

## Future improvements

- Better session memory summarization instead of simple turn limits.
- Better Hindi/Hinglish intent handling and evaluation.
- Admin dashboard for reviewing demo reservations.
- Real authentication and role-based access.
- Managed deployment setup for backend, database, and vector storage.
- More automated end-to-end browser tests for voice flows.
- Better observability for latency and streaming metrics.

## Notes

- I kept API keys out of the repository.
- The live demo link above is the Vercel frontend URL for this project.
- If you run this locally, make sure `VITE_API_URL` points to your running FastAPI backend.
