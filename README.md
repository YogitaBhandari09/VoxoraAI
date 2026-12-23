# ResortVoice AI

## FastAPI + React implementation

In addition to the preserved Streamlit demonstration, this repository now includes the production-oriented implementation requested:

- FastAPI backend: `backend/app`
- React + Vite frontend: `frontend`
- LangGraph conversation workflow: `backend/app/agent`
- SQLAlchemy reservation models: `backend/app/models`
- Hotel knowledge base: `knowledge_base`
- Rebuildable local RAG index scaffold: `backend/app/services/rag_service.py`
- Docker configuration: `Dockerfile`

Run the FastAPI backend:

```powershell
cd "D:\Projects(Major)\VoxoraAI"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Run the React frontend in a second terminal:

```powershell
cd "D:\Projects(Major)\VoxoraAI\frontend"
npm run dev
```

Open `http://localhost:5173`. Set `GEMINI_API_KEY` to enable Gemini text, audio transcription, and TTS. Without a key, deterministic FAQ and RAG fallback responses remain available.

ResortVoice AI is a polished Streamlit demonstration of an AI hotel receptionist for the fictional **The Palm Grove Resort** in Jaipur, Rajasthan. It supports typed and recorded English, Hindi, and Hinglish requests, room enquiries, deterministic availability and pricing, booking-enquiry collection, Gemini TTS playback, SQLite persistence, and a demo admin dashboard.

## Problem statement

Hotel guests often have to navigate separate pages or wait for human staff for routine questions. ResortVoice AI provides a conversational first point of contact while preserving deterministic control for inventory, prices, date validation, and enquiry submission.

> The hotel, room inventory, prices, reservations, and contact details are fictional demonstration data. This application does not confirm or process real reservations.

## Features

- Professional resort-themed Streamlit interface
- Streamlit text chat and browser microphone recording
- English, Hindi, and Hinglish language handling
- Gemini multimodal audio understanding
- Gemini TTS with a warm prebuilt receptionist voice
- Configurable AI model IDs
- Hotel knowledge loaded from `data/hotel_profile.json`
- Deterministic room availability and booking estimates
- Gradual booking-enquiry collection and confirmation
- SQLite enquiry storage
- Admin enquiries table
- Graceful missing-key, API, audio, and TTS fallbacks
- Automated pytest coverage

## Technology stack

- Python 3.10+
- Streamlit
- Google Gen AI Python SDK
- Gemini multimodal and TTS models
- SQLite
- Pydantic-compatible data validation patterns
- pytest

## Project structure

```text
ResortVoiceAI/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── data/
│   ├── hotel_profile.json
│   └── enquiries.db
├── services/
│   ├── gemini_service.py
│   ├── voice_service.py
│   ├── receptionist.py
│   └── availability_service.py
├── database/
│   ├── db.py
│   └── schema.sql
├── tests/
│   ├── test_availability.py
│   ├── test_database.py
│   └── test_receptionist.py
└── .streamlit/
    └── config.toml
```

## Local setup

Open PowerShell in the project directory.

```powershell
py -3.10 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Gemini features, set an environment variable:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
$env:GEMINI_AUDIO_MODEL="gemini-3.8-flash"
$env:GEMINI_TEXT_MODEL="gemini-3.8-flash"
$env:GEMINI_TTS_MODEL="gemini-3.8-flash-lite-tts"
$env:GEMINI_TTS_VOICE="Kore"
```

Alternatively, create `.streamlit/secrets.toml` locally with:

```toml
GEMINI_API_KEY = "YOUR_API_KEY"
GEMINI_AUDIO_MODEL = "gemini-3.8-flash"
GEMINI_TEXT_MODEL = "gemini-3.8-flash"
GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"
GEMINI_TTS_VOICE = "Kore"
```

Never commit `.env` or `.streamlit/secrets.toml`.

## Run locally

```powershell
streamlit run app.py
```

Open the URL printed by Streamlit, usually `http://localhost:8501`.

## Run tests

```powershell
python -m pytest -q
```

The tests mock Gemini where applicable and do not require an API key.

## Manual test guide

1. **Microphone permission denied:** Deny browser permission and verify the app remains usable by typing.
2. **Empty recording:** Record a nearly silent clip or stop immediately; verify the clear empty/unclear response.
3. **Hindi speech:** Say "मुझे दो लोगों के लिए एक कमरा चाहिए।".
4. **English speech:** Say "Do you have a swimming pool?"
5. **Hinglish speech:** Say "Family room ki availability next week hai?"
6. **Unclear speech:** Verify the app asks for retry or text fallback.
7. **Gemini API error:** Remove or invalidate the key and verify the text fallback.
8. **TTS error:** Set an unavailable TTS model and verify text remains visible.
9. **Missing API key:** Run without a key and confirm the local deterministic responses work.
10. **Multiple turns:** Ask for room prices, then ask for breakfast or availability.
11. **Duplicate submission:** Confirm the same enquiry twice and verify it is not duplicated.

## Example conversations

- "Hello."
- "Do you have a swimming pool?"
- "What are your room prices?"
- "I want to book a family room."
- "We are three people for 2027-03-10 to 2027-03-12."
- "मुझे दो लोगों के लिए एक कमरा चाहिए।"

Enquiries ask for missing name, contact number, dates, adults, children, and room type one at a time. The guest receives a summary and must reply `Yes` before SQLite stores the enquiry.

## Deployment — Streamlit Community Cloud

1. Create a GitHub repository and push this project.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **Create app**.
4. Choose the GitHub repository and branch.
5. Set the main file path to `app.py`.
6. Open **Advanced settings > Secrets** and add:

```toml
GEMINI_API_KEY = "YOUR_API_KEY"
GEMINI_AUDIO_MODEL = "gemini-3.8-flash"
GEMINI_TEXT_MODEL = "gemini-3.8-flash"
GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"
GEMINI_TTS_VOICE = "Kore"
```

7. Deploy and test the generated URL.
8. If deployment fails, open Streamlit Cloud logs and verify package installation, `app.py`, secrets, and model availability.

SQLite is suitable only for this demo. Community Cloud instances may replace local storage and do not provide a durable database. A real deployment should use a managed PostgreSQL database, encryption, access controls, audit logs, retention rules, and a compliant payment and guest-data process.

## Push to GitHub

Run these exact commands after creating an empty GitHub repository:

```powershell
cd "D:\Projects(Major)\VoxoraAI"
git init
git add .
git commit -m "Build ResortVoice AI hotel receptionist demo"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

If a GitHub repository already exists, use `git remote set-url origin ...` instead of `git remote add origin ...`.

## Recruiter demo script

1. Introduce the fictional Palm Grove Resort and explain that inventory and prices are local JSON data.
2. Ask: "Do you have a swimming pool?"
3. Ask: "What are your room prices?"
4. Start: "I want to book a family room."
5. Supply dates and guest counts step by step.
6. Review the confirmation summary and reply yes.
7. Open the Demo Enquiries tab and show the pending enquiry.
8. Demonstrate one microphone request and the spoken response.

## Known limitations

- SQLite storage is ephemeral on most hosted demo platforms.
- Browser microphone support and permissions vary by device.
- TTS and audio understanding depend on Gemini model availability and account entitlements.
- Some structured booking fields extracted from free text require additional clarification.
- This demo does not perform payments or send real reservations.
- The name "gemini-3.8-flash" and TTS model availability should be verified against the account and official model list before production use.

## Future production improvements

- Managed database and durable reservations
- Real PMS/channel-manager integration
- Authentication and role-based admin access
- CAPTCHA, rate limiting, consent, and PII retention controls
- Streaming responses and WebRTC audio
- SMS/email notifications
- Analytics and human-handoff queue
- Broader language and dialect coverage
- Automated end-to-end browser tests
