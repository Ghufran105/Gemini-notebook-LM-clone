import math
import re
from collections import Counter
from typing import Dict, List, Tuple

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves", "also", "may", "might", "must", "one",
    "two", "using", "used", "use", "page",
}


def tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    return [w for w in words if w not in STOPWORDS]


def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    raw = re.split(r"(?<=[.!?])\s+", cleaned)
    return [s.strip() for s in raw if len(s.strip()) >= 25]


def chunk_sources(
    sources: List[Dict[str, str]],
    chunk_size: int = 120,
    overlap: int = 25,
) -> List[Dict[str, str]]:
    """Splits active sources into overlapping word chunks with source metadata."""
    chunks: List[Dict[str, str]] = []
    for src in sources:
        words = src["content"].split()
        if not words:
            continue
        step = max(1, chunk_size - overlap)
        for i in range(0, len(words), step):
            segment = " ".join(words[i : i + chunk_size]).strip()
            if segment:
                chunks.append({"source": src["name"], "text": segment})
            if i + chunk_size >= len(words):
                break
    return chunks


def retrieve_bm25(
    query: str,
    sources: List[Dict[str, str]],
    top_k: int = 6,
    chunk_size: int = 120,
) -> List[Dict[str, str]]:
    """Pure-Python BM25 retriever for grounded Q&A and smart context selection."""
    chunks = chunk_sources(sources, chunk_size=chunk_size, overlap=25)
    if not chunks:
        return []

    query_tokens = tokenize(query)
    if not query_tokens:
        return chunks[:top_k]

    tokenized_docs = [tokenize(c["text"]) for c in chunks]
    num_docs = len(tokenized_docs)
    avg_dl = sum(len(d) for d in tokenized_docs) / max(1, num_docs)

    doc_freq: Counter = Counter()
    for doc in tokenized_docs:
        for term in set(doc):
            doc_freq[term] += 1

    k1 = 1.5
    b = 0.75
    scored: List[Tuple[float, Dict[str, str]]] = []

    for idx, doc in enumerate(tokenized_docs):
        if not doc:
            continue
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            df = doc_freq[term]
            idf = math.log(1 + (num_docs - df + 0.5) / (df + 0.5))
            freq = tf[term]
            score += idf * ((freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / max(1.0, avg_dl))))
        if score > 0:
            scored.append((score, chunks[idx]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def extract_top_keywords(sources: List[Dict[str, str]], top_n: int = 10) -> List[str]:
    counts: Counter = Counter()
    for src in sources:
        for tok in tokenize(src["content"]):
            if not tok.isdigit() and len(tok) > 3:
                counts[tok] += 1
    return [word for word, _ in counts.most_common(top_n)]


def extract_top_sentences(sources: List[Dict[str, str]], top_n: int = 6) -> List[Tuple[str, str]]:
    """Scores sentences by keyword density to build extractive summaries."""
    all_tokens = []
    sent_records: List[Tuple[str, str, List[str]]] = []
    for src in sources:
        for sent in split_sentences(src["content"]):
            toks = tokenize(sent)
            if len(toks) >= 5:
                all_tokens.extend(toks)
                sent_records.append((src["name"], sent, toks))

    if not sent_records:
        return []

    freq = Counter(all_tokens)
    max_freq = max(freq.values()) if freq else 1

    scored = []
    seen = set()
    for src_name, sent, toks in sent_records:
        norm_key = sent[:60].lower()
        if norm_key in seen:
            continue
        seen.add(norm_key)
        score = sum(freq[t] / max_freq for t in set(toks)) / (len(toks) ** 0.4)
        scored.append((score, src_name, sent))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(src, sent) for _, src, sent in scored[:top_n]]


def local_notebook_overview(sources: List[Dict[str, str]]) -> Dict:
    """Generates a Notebook Guide summary, topics, and starter questions with ZERO API keys."""
    if not sources:
        return {
            "summary": "Select at least one source to generate a Notebook Guide.",
            "topics": [],
            "questions": [],
        }

    top_sents = extract_top_sentences(sources, top_n=3)
    keywords = extract_top_keywords(sources, top_n=6)

    if top_sents:
        summary = " ".join(f"{sent} [{src}]" for src, sent in top_sents)
    else:
        summary = f"Loaded {len(sources)} source(s). Add richer text documents to generate a detailed summary."

    questions = []
    if len(keywords) >= 1:
        questions.append(f"What do the sources explain about {keywords[0]}?")
    if len(keywords) >= 2:
        questions.append(f"How are {keywords[0]} and {keywords[1]} connected in these materials?")
    if len(keywords) >= 3:
        questions.append(f"What are the main findings or details regarding {keywords[2]}?")
    while len(questions) < 3:
        questions.append("What are the key takeaways across the selected sources?")

    return {
        "summary": summary,
        "topics": [k.title() for k in keywords[:5]],
        "questions": questions[:3],
    }


def local_grounded_qa(query: str, sources: List[Dict[str, str]]) -> str:
    """Answers user questions strictly from active sources using BM25 retrieval (No API key)."""
    if not sources:
        return "⚠️ No sources are currently selected. Check at least one source in the left panel."

    hits = retrieve_bm25(query, sources, top_k=4, chunk_size=90)
    if not hits:
        return (
            "The selected sources do not contain direct matches for this question. "
            "Try rephrasing with keywords from your documents, or switch to Groq API Mode for deeper reasoning."
        )

    lines = ["**Grounded Answer (Local No-API-Key Mode):**\n"]
    for hit in hits:
        excerpt = hit["text"].strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:357].rsplit(" ", 1)[0] + "..."
        lines.append(f"- {excerpt} **[{hit['source']}]**")

    lines.append(
        "\n*Tip: Add a free Groq API key in the sidebar for full generative synthesis and deep conversational reasoning.*"
    )
    return "\n".join(lines)


def local_studio_artifact(artifact_type: str, sources: List[Dict[str, str]]) -> str:
    """Generates Study Guides, Briefing Docs, FAQs, Timelines, Mind Maps, and Flashcards locally."""
    if not sources:
        return "⚠️ Select at least one source first."

    keywords = extract_top_keywords(sources, top_n=10)
    top_sents = extract_top_sentences(sources, top_n=8)

    if artifact_type == "Study Guide":
        lines = ["# 📚 Study Guide (Local Mode)\n", "## 1. Key Concepts & Glossary"]
        for kw in keywords[:6]:
            hits = retrieve_bm25(kw, sources, top_k=1, chunk_size=60)
            context = hits[0]["text"][:220] + "..." if hits else "Mentioned across active sources."
            src = hits[0]["source"] if hits else sources[0]["name"]
            lines.append(f"- **{kw.title()}**: {context} [{src}]")

        lines.append("\n## 2. Practice Quiz Questions")
        for idx, kw in enumerate(keywords[:5], start=1):
            lines.append(f"{idx}. Explain the role and significance of **{kw}** based on the sources.")

        lines.append("\n## 3. Core Review Points")
        for src, sent in top_sents[:5]:
            lines.append(f"- {sent} [{src}]")
        return "\n".join(lines)

    if artifact_type == "Briefing Doc":
        lines = [
            "# 📋 Executive Briefing Document (Local Mode)\n",
            f"**Sources Analyzed:** {', '.join(s['name'] for s in sources)}\n",
            "## Executive Summary",
        ]
        for src, sent in top_sents[:3]:
            lines.append(f"- {sent} [{src}]")
        lines.append("\n## Key Themes")
        lines.append(", ".join(f"**{k.title()}**" for k in keywords[:8]))
        lines.append("\n## Supporting Highlights")
        for src, sent in top_sents[3:8]:
            lines.append(f"> {sent} [{src}]")
        return "\n".join(lines)

    if artifact_type == "FAQ":
        lines = ["# ❓ Frequently Asked Questions (Local Mode)\n"]
        for idx, kw in enumerate(keywords[:6], start=1):
            hits = retrieve_bm25(kw, sources, top_k=1, chunk_size=80)
            ans = hits[0]["text"][:300] if hits else "See source material."
            src = hits[0]["source"] if hits else sources[0]["name"]
            lines.append(f"### Q{idx}: What do the sources say about {kw.title()}?")
            lines.append(f"{ans}... [{src}]\n")
        return "\n".join(lines)

    if artifact_type == "Timeline":
        date_pattern = re.compile(
            r"\b(?:19\d{2}|20\d{2}|Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b",
            re.IGNORECASE,
        )
        events = []
        for src in sources:
            for sent in split_sentences(src["content"]):
                m = date_pattern.search(sent)
                if m:
                    events.append((m.group(0), sent, src["name"]))
        lines = ["# ⏳ Chronological Timeline (Local Mode)\n"]
        if events:
            for marker, sent, src_name in events[:12]:
                lines.append(f"- **{marker}** — {sent} [{src_name}]")
        else:
            lines.append("No explicit dates or years were detected. Sequential source highlights:")
            for idx, (src, sent) in enumerate(top_sents[:6], start=1):
                lines.append(f"- **Stage {idx}** — {sent} [{src}]")
        return "\n".join(lines)

    if artifact_type == "Mind Map":
        root = keywords[0].title() if keywords else "Notebook Topic"
        lines = [
            "# 🧠 Concept Mind Map (Local Mode)\n",
            "```text",
            f"📌 {root}",
        ]
        for idx, src in enumerate(sources):
            src_kws = extract_top_keywords([src], top_n=3)
            branch = "└──" if idx == len(sources) - 1 else "├──"
            lines.append(f"{branch} 📄 {src['name']}")
            prefix = "    " if idx == len(sources) - 1 else "│   "
            for k_idx, kw in enumerate(src_kws):
                sub = "└──" if k_idx == len(src_kws) - 1 else "├──"
                lines.append(f"{prefix}{sub} {kw.title()}")
        lines.append("```")
        return "\n".join(lines)

    return "\n".join(f"- {sent} [{src}]" for src, sent in top_sents)


def local_flashcards(sources: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Generates interactive Q&A flashcards locally without an API key."""
    keywords = extract_top_keywords(sources, top_n=8)
    cards = []
    for kw in keywords[:6]:
        hits = retrieve_bm25(kw, sources, top_k=1, chunk_size=75)
        if hits:
            cards.append(
                {
                    "question": f"What key information is provided about '{kw.title()}'?",
                    "answer": f"{hits[0]['text'][:280]}... [{hits[0]['source']}]",
                }
            )
    if not cards and sources:
        cards.append(
            {
                "question": f"What is covered in {sources[0]['name']}?",
                "answer": sources[0]["content"][:280],
            }
        )
    return cards


def local_podcast_script(sources: List[Dict[str, str]], focus_topic: str = "") -> List[Dict[str, str]]:
    """Builds a natural 2-host Deep Dive script from top extracted highlights (No API key)."""
    top_sents = extract_top_sentences(sources, top_n=6)
    keywords = extract_top_keywords(sources, top_n=5)
    topic_label = focus_topic.strip() if focus_topic.strip() else (", ".join(keywords[:3]) or "your uploaded sources")

    dialogue = [
        {
            "speaker": "Alex",
            "text": f"Welcome back to the Deep Dive! Today Maya and I are unpacking {len(sources)} source documents focused on {topic_label}.",
        },
        {
            "speaker": "Maya",
            "text": "I read through all of them, and there are some genuinely important insights packed in here. Let's jump straight into the biggest takeaway.",
        },
    ]

    for idx, (src, sent) in enumerate(top_sents[:6]):
        speaker = "Alex" if idx % 2 == 0 else "Maya"
        lead_in = (
            f"Looking at {src}, one key point stands out: "
            if idx % 2 == 0
            else f"Right, and building on that from {src}: "
        )
        dialogue.append({"speaker": speaker, "text": lead_in + sent})

    dialogue.append(
        {
            "speaker": "Alex",
            "text": "That really ties the whole notebook together. If you want an even deeper conversational breakdown, you can also connect a free Groq API key in the sidebar.",
        }
    )
    dialogue.append(
        {
            "speaker": "Maya",
            "text": "Thanks for listening to your Deep Dive Audio Overview!",
        }
    )
    return dialogue
