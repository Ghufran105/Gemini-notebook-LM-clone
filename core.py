import asyncio
import json
import os
import re
import tempfile
from typing import Dict, List, Optional, Tuple

import edge_tts
import requests
from bs4 import BeautifulSoup
from docx import Document
from groq import Groq
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi

from local_engine import (
    local_flashcards,
    local_grounded_qa,
    local_notebook_overview,
    local_podcast_script,
    local_studio_artifact,
    retrieve_bm25,
)

# Active Groq Production & Preview Models (Dec 2026)
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
MAX_CONTEXT_CHARS = 28000  # Keeps prompts fast and well within Groq free-tier TPM limits


# ==================== SOURCE EXTRACTION ====================
def extract_text_from_file(uploaded_file, groq_api_key: str = "") -> Tuple[str, str, str]:
    """Extracts text from PDF, DOCX, TXT, MD, CSV, JSON, code, or Audio files."""
    name = uploaded_file.name
    ext = os.path.splitext(name)[1].lower()

    if ext == ".pdf":
        reader = PdfReader(uploaded_file)
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(f"[Page {idx}]\n{txt.strip()}")
        return name, "\n\n".join(pages), "pdf"

    if ext == ".docx":
        doc = Document(uploaded_file)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return name, "\n\n".join(paragraphs), "docx"

    if ext in {".txt", ".md", ".csv", ".py", ".json", ".html", ".xml", ".js", ".cpp"}:
        raw = uploaded_file.read()
        content = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        return name, content.strip(), "text"

    if ext in {".mp3", ".wav", ".m4a", ".ogg", ".webm"}:
        if not groq_api_key.strip():
            raise ValueError("Audio file transcription requires a Groq API Key (Whisper Large V3 Turbo).")
        client = Groq(api_key=groq_api_key.strip())
        transcription = client.audio.transcriptions.create(
            file=(name, uploaded_file.getvalue()),
            model="whisper-large-v3-turbo",
            response_format="text",
        )
        return name, str(transcription).strip(), "audio"

    raise ValueError(f"Unsupported file type: {ext}")


def extract_youtube_id(url: str) -> str:
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11})(?:[&?/#]|$)",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"shorts\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url.strip())
        if match:
            return match.group(1)
    return ""


def extract_text_from_url(url: str) -> Tuple[str, str, str]:
    """Extracts transcripts from YouTube URLs or readable text from web pages."""
    url = url.strip()
    yt_id = extract_youtube_id(url)

    if yt_id:
        # Compatible with both youtube-transcript-api v1.x (.fetch) and v0.x (.get_transcript)
        try:
            api = YouTubeTranscriptApi()
            if hasattr(api, "fetch"):
                fetched = api.fetch(yt_id)
                full_text = " ".join(
                    chunk.text if hasattr(chunk, "text") else chunk["text"] for chunk in fetched
                )
            else:
                transcript_list = YouTubeTranscriptApi.get_transcript(yt_id)
                full_text = " ".join(chunk["text"] for chunk in transcript_list)
        except Exception:
            transcript_list = YouTubeTranscriptApi.get_transcript(yt_id)
            full_text = " ".join(chunk["text"] for chunk in transcript_list)
        return f"YouTube ({yt_id})", full_text.strip(), "youtube"

    headers = {"User-Agent": "Mozilla/5.0 (compatible; NotebookLMClone/2.0)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else url
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
    return f"Web: {title[:50]}", "\n".join(lines), "web"


# ==================== CONTEXT BUILDER ====================
def build_smart_context(
    sources: List[Dict[str, str]],
    query: str = "",
    max_chars: int = MAX_CONTEXT_CHARS,
) -> str:
    """
    Formats active sources into XML blocks.
    If sources exceed max_chars, automatically uses BM25 retrieval so large textbooks never fail.
    """
    if not sources:
        return ""

    full_blocks = [f'<source name="{s["name"]}">\n{s["content"]}\n</source>' for s in sources]
    combined = "\n\n".join(full_blocks)
    if len(combined) <= max_chars:
        return combined

    # Smart BM25 retrieval fallback for large notebooks
    if query.strip():
        chunks = retrieve_bm25(query, sources, top_k=14, chunk_size=220)
        blocks = [f'<source name="{c["source"]}">\n{c["text"]}\n</source>' for c in chunks]
        return "\n\n".join(blocks)[:max_chars]

    # Balanced truncation across all sources for global summaries
    per_source = max(1000, max_chars // len(sources))
    trimmed = [f'<source name="{s["name"]}">\n{s["content"][:per_source]}\n</source>' for s in sources]
    return "\n\n".join(trimmed)


# ==================== LLM CALLER (GROQ / OLLAMA) ====================
def _parse_json_safe(raw_text: str):
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise


def call_llm(
    provider: str,
    prompt: str,
    system_instruction: str = "",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.25,
    json_mode: bool = False,
    ollama_url: str = "http://localhost:11434",
) -> str:
    """Unified caller for Groq Cloud API or local Ollama."""
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    if provider == "Groq API":
        if not api_key or not api_key.strip():
            raise ValueError("Missing GROQ_API_KEY.")
        client = Groq(api_key=api_key.strip())
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        completion = client.chat.completions.create(**kwargs)
        return completion.choices[0].message.content or ""

    if provider == "Ollama (Local LLM)":
        payload = {
            "model": model or "llama3.2",
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_mode:
            payload["format"] = "json"
        resp = requests.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")

    raise ValueError(f"Unsupported provider: {provider}")


# ==================== NOTEBOOKLM FEATURES ====================
def generate_notebook_overview(
    sources: List[Dict[str, str]],
    provider: str = "Free Local (No API Key)",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    ollama_url: str = "http://localhost:11434",
) -> Dict:
    """Generates Notebook Guide: summary, topic chips, and 3 clickable starter questions."""
    if not sources:
        return {"summary": "Select at least one source to generate a Notebook Guide.", "topics": [], "questions": []}

    if provider == "Free Local (No API Key)" or (provider == "Groq API" and not api_key.strip()):
        return local_notebook_overview(sources)

    context = build_smart_context(sources)
    prompt = f"""Analyze the provided sources and return a JSON object with exactly three keys:
1. "summary": A clear 3-4 sentence executive overview synthesizing all active sources.
2. "topics": A list of 4-5 short topic tags (2-3 words each).
3. "questions": A list of 3 insightful, specific questions a researcher would ask about these sources.

SOURCES:
{context}
"""
    raw = call_llm(
        provider=provider,
        prompt=prompt,
        system_instruction="You are NotebookLM. Respond ONLY with valid JSON.",
        api_key=api_key,
        model=model,
        temperature=0.3,
        json_mode=True,
        ollama_url=ollama_url,
    )
    try:
        data = _parse_json_safe(raw)
        return {
            "summary": data.get("summary", raw),
            "topics": data.get("topics", []),
            "questions": data.get("questions", []),
        }
    except Exception:
        return {"summary": raw, "topics": [], "questions": []}


def ask_grounded_question(
    query: str,
    sources: List[Dict[str, str]],
    chat_history: List[Dict[str, str]],
    provider: str = "Free Local (No API Key)",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    ollama_url: str = "http://localhost:11434",
) -> str:
    """Answers strictly from active sources with inline [Source Name] citations."""
    if not sources:
        return "⚠️ No sources are currently selected. Check at least one source in the left panel."

    if provider == "Free Local (No API Key)" or (provider == "Groq API" and not api_key.strip()):
        return local_grounded_qa(query, sources)

    context = build_smart_context(sources, query=query)
    system_instruction = (
        "You are an AI research assistant modeled after Google NotebookLM. "
        "Answer user questions STRICTLY using facts contained in the provided <source> blocks. "
        "Cite every factual claim inline using the exact source name in brackets, e.g., [Source Name]. "
        "If the sources do not contain the answer, clearly say: "
        "'The selected sources do not contain information to answer this question.' "
        "Never fabricate facts outside the sources."
    )
    history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:])
    prompt = f"""ACTIVE SOURCES:
{context}

RECENT CONVERSATION:
{history_text}

USER QUESTION:
{query}
"""
    return call_llm(
        provider=provider,
        prompt=prompt,
        system_instruction=system_instruction,
        api_key=api_key,
        model=model,
        temperature=0.2,
        ollama_url=ollama_url,
    )


def generate_studio_artifact(
    artifact_type: str,
    sources: List[Dict[str, str]],
    provider: str = "Free Local (No API Key)",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    ollama_url: str = "http://localhost:11434",
) -> str:
    """Generates Study Guide, Briefing Doc, FAQ, Timeline, or Mind Map."""
    if not sources:
        return "⚠️ Select at least one source first."

    if provider == "Free Local (No API Key)" or (provider == "Groq API" and not api_key.strip()):
        return local_studio_artifact(artifact_type, sources)

    instructions = {
        "Study Guide": (
            "Create a comprehensive Study Guide from the sources including: "
            "1) Short-Answer Quiz (5 questions) + separate Answer Key, "
            "2) 3 Essay/Discussion Prompts, and "
            "3) Glossary of Key Terms with clear definitions."
        ),
        "Briefing Doc": (
            "Create an Executive Briefing Document with: "
            "1) Executive Summary, "
            "2) Key Themes & Findings (with inline [Source Name] citations), and "
            "3) Notable Quotes, Metrics, or Conclusions."
        ),
        "FAQ": (
            "Generate a detailed Frequently Asked Questions (FAQ) document covering the 8 most "
            "important questions answered by these sources, with thorough cited answers."
        ),
        "Timeline": (
            "Extract a chronological Timeline of all dates, events, milestones, or sequential stages "
            "mentioned in the sources. Format cleanly with dates/stages in bold."
        ),
        "Mind Map": (
            "Create a clean hierarchical Concept Mind Map of all key themes and subtopics across the sources. "
            "Provide both an indented ASCII tree inside a ```text``` block AND a brief bullet summary of connections."
        ),
    }

    context = build_smart_context(sources)
    prompt = f"""Task: {instructions[artifact_type]}
Cite sources inline using [Source Name]. Rely strictly on the provided sources.

SOURCES:
{context}
"""
    return call_llm(
        provider=provider,
        prompt=prompt,
        system_instruction="You are NotebookLM Studio. Produce polished, structured Markdown documents.",
        api_key=api_key,
        model=model,
        temperature=0.3,
        ollama_url=ollama_url,
    )


def generate_flashcards(
    sources: List[Dict[str, str]],
    provider: str = "Free Local (No API Key)",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    ollama_url: str = "http://localhost:11434",
) -> List[Dict[str, str]]:
    """Generates interactive study flashcards."""
    if not sources:
        return []

    if provider == "Free Local (No API Key)" or (provider == "Groq API" and not api_key.strip()):
        return local_flashcards(sources)

    context = build_smart_context(sources)
    prompt = f"""Generate 6 high-value study flashcards strictly from the sources.
Return a JSON object with a single key "cards" containing an array of objects, each with:
- "question": concise front-of-card question
- "answer": clear back-of-card answer with [Source Name] citation

SOURCES:
{context}
"""
    raw = call_llm(
        provider=provider,
        prompt=prompt,
        system_instruction="You are NotebookLM. Respond ONLY with valid JSON.",
        api_key=api_key,
        model=model,
        temperature=0.3,
        json_mode=True,
        ollama_url=ollama_url,
    )
    try:
        data = _parse_json_safe(raw)
        cards = data.get("cards", data) if isinstance(data, dict) else data
        if isinstance(cards, list) and cards:
            return cards
    except Exception:
        pass
    return local_flashcards(sources)


# ==================== AUDIO OVERVIEW (2-HOST DEEP DIVE PODCAST) ====================
async def _synthesize_podcast_mp3(dialogue: List[Dict[str, str]], output_path: str) -> None:
    """Renders 2-host dialogue into a single MP3 using free Microsoft Edge Neural TTS."""
    voices = {
        "Alex": "en-US-AndrewNeural",
        "Maya": "en-US-AvaNeural",
    }
    with open(output_path, "wb") as outfile:
        for turn in dialogue:
            speaker = turn.get("speaker", "Alex")
            line = turn.get("text", "").strip()
            if not line:
                continue
            voice = voices.get(speaker, "en-US-AndrewNeural")
            communicate = edge_tts.Communicate(line, voice)
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    outfile.write(chunk["data"])


def generate_audio_overview(
    sources: List[Dict[str, str]],
    focus_topic: str = "",
    provider: str = "Free Local (No API Key)",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    ollama_url: str = "http://localhost:11434",
) -> Tuple[str, str]:
    """Generates a 2-host Deep Dive podcast script and compiles it into an MP3 file."""
    if not sources:
        raise ValueError("Select at least one source before generating an Audio Overview.")

    if provider == "Free Local (No API Key)" or (provider == "Groq API" and not api_key.strip()):
        dialogue = local_podcast_script(sources, focus_topic)
    else:
        context = build_smart_context(sources, query=focus_topic)
        focus_line = f"Focus specifically on: {focus_topic}." if focus_topic.strip() else ""
        prompt = f"""Write an engaging, natural 2-host podcast script ("Deep Dive") discussing the provided sources, modeled after Google NotebookLM's Audio Overview.
Hosts:
- "Alex": Curious, energetic lead host who frames big ideas and analogies.
- "Maya": Analytical co-host who unpacks specifics, nuances, and surprising details from the sources.

Rules:
- Keep exchanges snappy (2-4 sentences per turn), conversational, and grounded strictly in the sources.
- Aim for 12 to 16 total turns.
- {focus_line}
- Return a JSON object with a single key "dialogue" containing an array of objects, each with "speaker" ("Alex" or "Maya") and "text" (spoken dialogue only, no markdown or stage directions).

SOURCES:
{context}
"""
        raw = call_llm(
            provider=provider,
            prompt=prompt,
            system_instruction="You are NotebookLM Audio Overview generator. Return ONLY valid JSON.",
            api_key=api_key,
            model=model,
            temperature=0.6,
            json_mode=True,
            ollama_url=ollama_url,
        )
        try:
            parsed = _parse_json_safe(raw)
            dialogue = parsed.get("dialogue", parsed) if isinstance(parsed, dict) else parsed
            if not isinstance(dialogue, list) or not dialogue:
                dialogue = local_podcast_script(sources, focus_topic)
        except Exception:
            dialogue = local_podcast_script(sources, focus_topic)

    transcript_md = "\n\n".join(f"**{t['speaker']}:** {t['text']}" for t in dialogue)

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp_path = tmp_file.name
    tmp_file.close()

    try:
        asyncio.run(_synthesize_podcast_mp3(dialogue, tmp_path))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_synthesize_podcast_mp3(dialogue, tmp_path))
        loop.close()

    return tmp_path, transcript_md
