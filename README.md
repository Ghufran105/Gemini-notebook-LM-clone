# 📓 NotebookLM Open Studio (Streamlit + Groq + Free Local Mode)

A full-featured open-source **Google NotebookLM clone** built with Python and **Streamlit**. Works **100% free without an API key** (using a built-in BM25/Extractive engine + Microsoft Edge Neural TTS) and supercharges with **Groq API** or **Ollama** whenever you want full LLM reasoning.

## ✨ Features

- **Multi-Notebook Workspace (SQLite Persistence)**: Create, rename, switch, and delete notebooks. All sources, chats, and notes persist across page refreshes.
- **Multi-Source Ingestion**:
  - Upload **PDF**, **DOCX**, **TXT**, **Markdown**, **CSV**, **JSON**, and code files
  - Import **Websites / Articles** and **YouTube Videos** (automatic transcript extraction)
  - Paste raw text directly ("Copied Text")
  - Transcribe **Audio files (MP3/WAV/M4A)** via Groq Whisper Large V3 Turbo
- **3 AI Modes**:
  1. **Free Local (No API Key)** — Works out of the box with zero cost using pure-Python BM25 retrieval + extractive synthesis.
  2. **Groq API** — Ultra-fast inference (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`).
  3. **Ollama (Local LLM)** — Run local open-weight models completely offline.
- **Notebook Guide & Grounded Chat**: Auto-generated executive summary, topic pills, clickable starter questions, and source-grounded Q&A with `[Source Name]` inline citations.
- **NotebookLM Studio**:
  - 🎧 **Audio Overview**: 2-host Deep Dive podcast (`Alex` & `Maya`) rendered to downloadable `.mp3` with full transcript.
  - 📚 **Study Guide**, 📋 **Briefing Doc**, ❓ **FAQ**, ⏳ **Timeline**, 🧠 **Mind Map**, and 🃏 **Interactive Flashcards**.
  - 📝 **Notes Workspace**: Pin chat answers, edit Markdown notes, export `.md`, or **Convert Note to Source**.

## 🚀 Quick Start (Local)

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/notebooklm-clone.git
cd notebooklm-clone

# 2. Create & activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Add your Groq API key
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_... (or leave blank for Free Local Mode)

# 5. Launch Streamlit
streamlit run app.py
```

## ☁️ Deploy Free on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch `main`, and main file `app.py`.
4. *(Optional)* Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_api_key"
   ```
5. Click **Deploy**.
