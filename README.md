# 🗒️ AI Meeting Assistant

> Transcribe, summarize, and chat with your meetings — locally and for free.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/orchestration-LangChain-1C3C3C.svg)](https://www.langchain.com/)
[![Whisper](https://img.shields.io/badge/ASR-OpenAI%20Whisper-412991.svg)](https://github.com/openai/whisper)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

AI Meeting Assistant turns a YouTube link or an audio/video file into a clean transcript, a summary, action items, key decisions, and a chat interface grounded in the meeting content — all powered by **local Whisper transcription** and **Google's free Gemini API**, so there's no paid transcription or LLM bill to run it.

---

## ✨ Features

- 🎥 **Flexible input** — paste a YouTube URL or upload an audio/video file directly
- 🗣️ **Local transcription** — runs OpenAI Whisper on your own machine, no audio leaves your device for ASR
- 🌐 **Hindi → English translation** — automatically detects and translates Hindi audio during transcription
- 🧠 **AI-generated insights** — title, summary, action items, key decisions, and open questions, built with LangChain LCEL chains
- 💬 **Chat with your meeting (RAG)** — ask follow-up questions answered directly from the transcript, using ChromaDB + Google embeddings
- 📤 **Export** — download results as a `.txt` or `.pdf` file
- 🖥️ **Streamlit UI** — simple browser interface, no command line needed day-to-day

---

## 🧩 How it works

```
YouTube URL / Uploaded file
        │
        ▼
  Audio extraction (yt-dlp / ffmpeg)
        │
        ▼
  Local Whisper transcription  ──▶  Hindi→English translation (if needed)
        │
        ▼
  LangChain LCEL chains (Gemini)
        │
        ├──▶ Title
        ├──▶ Summary
        ├──▶ Action items
        ├──▶ Key decisions
        └──▶ Open questions
        │
        ▼
  ChromaDB + Google Embeddings (RAG)
        │
        ▼
  Streamlit UI ──▶ Chat, view insights, export PDF/TXT
```

---

## 🛠️ Tech stack

| Layer | Tool |
|---|---|
| Audio/video ingestion | `yt-dlp`, `ffmpeg`, `pydub` |
| Speech-to-text | `openai-whisper` (local) |
| Translation | `deep-translator` |
| LLM orchestration | `langchain` (LCEL) |
| LLM + embeddings | Google Gemini (`langchain-google-genai`) — free tier |
| Vector store / RAG | `chromadb` |
| UI | `streamlit` |
| Export | `fpdf2` |

---

## 📦 Installation

### Prerequisites

- Python 3.10 or higher
- `ffmpeg` installed on your system (required by Whisper and pydub)

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt update && sudo apt install ffmpeg

# Windows (using Chocolatey)
choco install ffmpeg
```

### Setup

```bash
# Clone the repo
git clone https://github.com/<your-username>/ai-meeting-assistant.git
cd ai-meeting-assistant

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configure your API key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).

> ⚠️ **Never commit your `.env` file.** It's already listed in `.gitignore`.

---

## 🚀 Usage

### Streamlit UI (recommended)

```bash
streamlit run app.py
```

This opens the app in your browser, where you can:
1. Paste a YouTube URL or upload a file in the sidebar
2. Click **Process meeting**
3. Browse the Summary, Action Items, Decisions, Questions, and Transcript tabs
4. Use the **Chat** tab to ask follow-up questions
5. Export your results as PDF or TXT

### Command-line interface

```bash
python cli.py
```

Follow the prompts to enter a file path or URL and view results directly in the terminal.

---

## 📁 Project structure

```
ai-meeting-assistant/
├── app.py                  # Streamlit UI
├── cli.py                  # Command-line entry point
├── Core/
│   ├── transcribes.py      # Whisper transcription + translation
│   ├── summarize.py        # Title & summary generation (LCEL)
│   ├── extractor.py        # Action items, decisions, questions (LCEL)
│   └── Rag_engine.py       # ChromaDB-backed RAG chat
├── utils/
│   └── audio_processor.py  # YouTube download / file handling
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Configuration notes

- **Whisper model size** — by default this uses a balanced model size. For faster (but less accurate) transcription, or for GPU acceleration, check the model setting inside `Core/transcribes.py`.
- **Free-tier rate limits** — Gemini's free tier has request-per-minute limits. Processing very long meetings may need retries; consider chunking long transcripts if you hit limits.
- **Language detection** — set the language selector to `hindi` if your audio is in Hindi; the pipeline will translate it to English before summarization.

---

## 🗺️ Roadmap

- [ ] Speaker diarization (who said what)
- [ ] Multi-language support beyond Hindi/English
- [ ] Meeting history / saved sessions
- [ ] Slack/email export integration

---

## 🤝 Contributing

Contributions are welcome. Please open an issue first to discuss what you'd like to change, then submit a pull request.

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes
4. Push and open a PR

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [OpenAI Whisper](https://github.com/openai/whisper) for local transcription
- [LangChain](https://www.langchain.com/) for chain orchestration
- [Google Gemini](https://ai.google.dev/) for free-tier summarization and embeddings
- [Streamlit](https://streamlit.io/) for the UI framework