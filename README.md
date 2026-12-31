# VIDHYA OFFLINE

Offline-first AI learning platform for school students (**Classes 1–12**), built to run locally on **4–8 GB RAM Windows laptops (CPU-only)** with **zero internet connection, cloud APIs, or online fonts at runtime**.

## Features

- **My Books (Offline Textbook Indexing & OCR)**
  - Upload digital or image-scanned PDF textbooks (`PyMuPDF`).
  - Automatic offline OCR for **English** (`PP-OCRv5`), **Hindi** (`devanagari_PP-OCRv5_mobile_rec_onnx`), and **Kannada** (`EasyOCR kannada_g2` exported to ONNX) with automatic skew correction and superscript/subscript box merging.
  - Multilingual vector indexing in **LanceDB** using `paraphrase-multilingual-MiniLM-L12-v2` so Hindi or mixed-language questions retrieve relevant pages across English and Indian-language textbooks.
- **AI Tutor (Streaming RAG + Grade & Language Adaptation)**
  - Switch between **General Tutor** and **Textbook Mode** with live token streaming, **Stop** button, and clickable **book + page citations** with excerpt popovers.
  - One-click **Explain simpler** and **Give an example** follow-up buttons on Tutor replies, Summary sections, Quiz explanations, and Exam Revision cards.
  - Adapts depth and vocabulary for Classes 1–12 across supported languages (`English`, `Hindi`, `Hinglish`, `Kannada`, `Tamil`, `Telugu`, `Malayalam` — quality depends on the selected local Ollama model).
- **Offline Voice Input (STT) & Optional Text-to-Speech (TTS)**
  - **English STT:** `Systran/faster-whisper-small` (`int8`, `faster-whisper-base` fallback) with VAD, domain prompt, DC removal, and edge silence padding (`7.01%` benchmark WER).
  - **Hindi & Kannada STT:** Single multilingual `AI4Bharat IndicConformer 600M (ONNX int8)` model with silence-floor rejection and chunking for long recordings (`10.32%` Hindi WER, `9.22%` Kannada normalized WER). Only one STT model family is kept in RAM at a time alongside Ollama.
  - **Transcript Review:** Edit recognized voice queries before sending.
- **Interactive Mind Maps**
  - Expand/collapse concept hierarchy, click any node for a textbook-grounded explanation + example, export to **PNG** or **PDF**, and save to Saved Materials.
- **Spaced-Repetition Flashcards (SM-2)**
  - Auto-enrolls flashcards into SQLite with `Again` / `Hard` / `Good` / `Easy` scheduling, keyboard shortcuts (`Space`, `1`–`4`, arrow keys), due-card queue, per-book filtering, and Dashboard due counter.
- **Quiz Generator, Exam Revision Mode & Progress Dashboard**
  - Schema-validated MCQ quizzes with retry logic, anti-repeat history, saved quiz attempt review, and PDF export (questions-only or with answers).
  - **Exam Revision Mode:** Generates high-yield key points, likely short/long exam questions with marks & model answers, and a live countdown **Timed Test** that auto-submits at `00:00`.
  - **Progress & Weak Topics Dashboard:** Aggregates quiz & exam attempts by topic/book, plots accuracy trends, surfaces weak topics (`<80%`), and links directly to targeted quiz or Tutor practice.
- **Accessibility & Student Comfort**
  - Light / Dark themes, **4-step adjustable text size** (`Small`, `Medium`, `Large`, `Extra Large`) via Topbar `A-`/`A+` or Settings, `Skip to main content` link, `Escape`-dismissible navigation drawer, `prefers-reduced-motion` support, and full keyboard/screen-reader labels.

---

## System Requirements

- **OS:** Windows 10/11 (or Linux/macOS with Python & Node.js)
- **RAM:** 8 GB recommended when running Ollama (`gemma2:2b` or `llama3.2`) + embeddings + speech/OCR models (~4 GB works with lightweight quantization and single-model eviction)
- **Prerequisites:** Python 3.11–3.13, Node.js 18+, and [Ollama](https://ollama.com/)

---

## Quick Setup (Windows)

Run the one-command setup script from PowerShell in the project root:

```powershell
.\setup.ps1
```

This creates `.venv`, installs `requirements.txt`, builds `frontend/` into `./static`, creates `.env` if absent, pulls/checks the local Ollama model, and downloads offline models (skipping anything already present). Use `.\setup.ps1 -SkipDownloads` to skip Hugging Face model downloads.

Launch the app offline anytime with:

```powershell
.\start.ps1
```

Then open **`http://127.0.0.1:8000`**.

### Manual Setup

1. **Environment:** `Copy-Item .env.example .env`
2. **Backend:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. **Frontend Build (into `./static`):**
   ```powershell
   Set-Location frontend
   npm.cmd install
   npm.cmd run build
   Set-Location ..
   ```
4. **Local Ollama LLM:** `ollama pull gemma2:2b` (recommended default; `llama3.2:latest` and `qwen2.5:3b` also selectable in **Student Profile**).
5. **Run Backend Route Tests (isolated temp DB & uploads):**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

---

## Local Models & Licences

| Component | Model / Package | Licence | Purpose |
|---|---|---|---|
| Embeddings | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 | Multilingual RAG search |
| English / Indic STT | `manasdutta04/indic-conformer-600m-multilingual-onnx` (AI4Bharat IndicConformer 600M) | MIT | Hindi, Hinglish, Kannada, Tamil, Telugu, Malayalam STT |
| English Fallback STT | `Systran/faster-whisper-small` / `faster-whisper-base` (`int8`) | MIT | English offline STT & fallback |
| Hindi Neural TTS (optional) | `rhasspy/piper` (`hi_IN-rohan-medium`) + `pyttsx3` | MIT / MPL-2.0 | Offline read-aloud when voice pack installed |
| Offline OCR | `rapidocr-onnxruntime`, `monkt/paddleocr-onnx` (`PP-OCRv5` det/en), `PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx`, `JaidedAI/EasyOCR` (`kannada_g2` v1.2 ONNX export) | Apache-2.0 | English, Hindi & Kannada scanned PDF OCR |
| Indic Translation (optional) | `facebook/nllb-200-distilled-600M` (`CTranslate2 int8`) | CC-BY-NC-4.0 | Fast offline localization of summaries, quizzes, flashcards, mind maps & tutor replies into Kannada, Hindi, Tamil, Telugu & Malayalam (unloaded after each request) |
| PDF Engine | `PyMuPDF` (`pymupdf`) | AGPL-3.0 | PDF parsing, rendering & HTML-to-PDF export |

### Open-Source Inspirations & Credits

Design and architectural ideas studied from permissive open-source offline AI projects (no source code copied verbatim unless permissive licence noted; runtime code is original):

- **[Kotaemon](https://github.com/Cinnamon/kotaemon)** (Apache-2.0) — RAG citation-first presentation with expandable source snippet previews.
- **[Open Notebook](https://github.com/lfnovo/open-notebook)** (MIT) — SQLite-backed study artifact persistence and clean multi-view study workspace patterns.
- **[AnythingLLM](https://github.com/Mintplex-Labs/anything-llm)** (MIT) — Document-scoped workspace UX and per-collection retrieval controls.
- **[PrivateGPT](https://github.com/zylon-ai/private-gpt)** (Apache-2.0) — Fully local decoupled embedding + LLM pipeline design.

---

## Known Limitations

- **Kannada OCR Model Note:** `setup.ps1` downloads `det.onnx` + `english` + `hindi` PP-OCRv5 automatically; `backend/models/ocr/kannada/rec.onnx` is exported from Apache-2.0 `JaidedAI/EasyOCR` v1.2 (`kannada.pth`) via PyTorch/ONNX if not already present.
- **Voice Input Script Behavior:** Hinglish voice input transcribes via Hindi/Devanagari acoustic modeling, and `Kannada`/`Tamil`/`Telugu`/`Malayalam` output native script via IndicConformer; students can review and edit the transcript box before sending.
- **Optional TTS Voices:** Only English (`SAPI5`) and Hindi (`Piper hi_IN-rohan-medium`) voices are installed by default; other languages display a clear text-only indicator until compatible offline voice packs are added.
- **Small Local LLMs on 4–8 GB RAM:** Accuracy and non-English fluency vary by Ollama model (`gemma2:2b` vs `llama3.2`); Textbook Mode is recommended for curriculum fidelity.
