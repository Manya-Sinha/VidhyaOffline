# VIDHYA OFFLINE

Offline-first AI learning platform for school students (Classes 1–12), featuring textbook-grounded RAG tutoring, chapter/key-point summaries, MCQ quizzes with attempt review, flashcards, Saved Materials with PDF export, and local offline voice input/output.

- **Frontend** – React 18 + Vite 5
- **Backend** – FastAPI + SQLModel (SQLite)
- **Local LLM** – Ollama (`llama3.2:latest`)
- **Vector Store & Embeddings** – LanceDB + `all-MiniLM-L6-v2`
- **Offline Speech** – `faster-whisper-base` (STT) + OS TTS (`pyttsx3`)
- **PDF Processing & Export** – PyMuPDF (`pymupdf`)

## System Requirements

- **OS:** Windows 10/11 (or Linux/macOS with Python & Node.js)
- **RAM:** 4–8 GB minimum (8 GB recommended when running Ollama + embeddings + Whisper)
- **Prerequisites:** Python 3.11–3.13, Node.js 18+, and [Ollama](https://ollama.com/)

## Setup After Cloning

### 1. Configure Environment

From the project root, copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Default values in `.env.example` connect to SQLite (`sqlite:///./vidhya.db`) and local Ollama (`http://localhost:11434/api/chat`, `LLM_MODEL=llama3.2:latest`).

### 2. Install Python Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Install Frontend Dependencies & Build UI

*(On Windows PowerShell, use `npm.cmd` if `npm.ps1` execution is restricted.)*

```powershell
Set-Location frontend
npm.cmd install
npm.cmd run build
Set-Location ..
```

`npm.cmd run build` generates the production frontend into the root `static/` folder so the FastAPI backend can serve the entire app on port `8000`.

### 4. Pull / Download Required Local AI Models (One-Time Setup)

1. **Ollama LLM:**
   ```powershell
   ollama pull llama3.2:latest
   ```
2. **Offline Embedding Model (`all-MiniLM-L6-v2`, ~87 MB, required for Textbook RAG):**
   ```powershell
   .\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('backend/models/all-MiniLM-L6-v2')"
   ```
3. **Offline Speech-to-Text Model (`faster-whisper-base`, ~141 MB, required for AI Tutor microphone input):**
   ```powershell
   .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-base', local_dir='backend/models/faster-whisper-base')"
   ```

Once these models are downloaded, the application runs completely offline with no internet connection or cloud APIs.

## Running the Application

Ensure Ollama is running locally, then start the backend from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser.

### Optional: Frontend Development Server (Hot Reload)

If developing frontend changes, run Vite in a second terminal alongside the backend:

```powershell
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1
```

Then open **`http://127.0.0.1:5173`** (Vite proxies `/api` requests to `http://127.0.0.1:8000`).

## Known Limitations

- **Scanned PDFs:** Textbook extraction uses PyMuPDF selectable text. Image-only scanned PDFs return a clear warning until OCR is wired into the workflow.
- **Offline Speech Accuracy & TTS Voices:** `faster-whisper-base` supports English and Hindi well, while Kannada, Tamil, Telugu, and Malayalam have limited accuracy on the lightweight `base` model. Local text-to-speech (`pyttsx3`) uses voices installed on the host OS (Windows SAPI5 ships with English voices by default).
