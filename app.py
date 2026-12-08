import os
import streamlit as st
from dotenv import load_dotenv

from core import (
    DEFAULT_GROQ_MODEL,
    GROQ_MODELS,
    ask_grounded_question,
    extract_text_from_file,
    extract_text_from_url,
    generate_audio_overview,
    generate_flashcards,
    generate_notebook_overview,
    generate_studio_artifact,
)
from database import NotebookDB

load_dotenv()

st.set_page_config(
    page_title="NotebookLM Open Studio",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# NotebookLM-inspired dark workspace styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    .overview-card {
        background: linear-gradient(135deg, rgba(138, 180, 248, 0.10), rgba(168, 199, 250, 0.04));
        border: 1px solid rgba(138, 180, 248, 0.28);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
    }
    .topic-pill {
        display: inline-block;
        background: rgba(138, 180, 248, 0.16);
        color: #A8C7FA;
        border: 1px solid rgba(138, 180, 248, 0.30);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.78rem;
        margin-right: 0.35rem;
        margin-top: 0.4rem;
    }
    .flashcard-box {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

db = NotebookDB()


def get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


def init_state():
    notebooks = db.list_notebooks()
    if not notebooks:
        first_id = db.create_notebook("My First Notebook")
        notebooks = db.list_notebooks()
    else:
        first_id = notebooks[0]["id"]

    env_groq = get_secret_or_env("GROQ_API_KEY", "")
    defaults = {
        "active_notebook_id": first_id,
        "provider": "Groq API" if env_groq else "Free Local (No API Key)",
        "groq_api_key": env_groq,
        "groq_model": DEFAULT_GROQ_MODEL,
        "ollama_url": get_secret_or_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model": "llama3.2",
        "pending_prompt": None,
        "audio_path": None,
        "audio_transcript": "",
        "flashcards": [],
        "fc_index": 0,
        "fc_show_answer": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

notebooks = db.list_notebooks()
notebook_map = {n["id"]: n for n in notebooks}
if st.session_state.active_notebook_id not in notebook_map:
    st.session_state.active_notebook_id = notebooks[0]["id"]

active_nb = notebook_map[st.session_state.active_notebook_id]
nb_id = active_nb["id"]
all_sources = db.list_sources(nb_id)
selected_sources = [s for s in all_sources if s["selected"]]


def active_model_name() -> str:
    if st.session_state.provider == "Groq API":
        return st.session_state.groq_model
    if st.session_state.provider == "Ollama (Local LLM)":
        return st.session_state.ollama_model
    return "local-bm25"


def refresh_overview(sources_list):
    active_list = [s for s in sources_list if s["selected"]]
    if not active_list:
        db.save_overview(nb_id, None)
        return
    with st.spinner("Synthesizing Notebook Guide..."):
        ov = generate_notebook_overview(
            sources=active_list,
            provider=st.session_state.provider,
            api_key=st.session_state.groq_api_key,
            model=active_model_name(),
            ollama_url=st.session_state.ollama_url,
        )
        db.save_overview(nb_id, ov)


# ==================== LEFT SIDEBAR: NOTEBOOKS, AI ENGINE & SOURCES ====================
with st.sidebar:
    st.title("📓 NotebookLM")

    # 1. Multi-Notebook Switcher
    nb_ids = [n["id"] for n in notebooks]
    selected_nb_id = st.selectbox(
        "Active Notebook",
        options=nb_ids,
        index=nb_ids.index(nb_id),
        format_func=lambda i: notebook_map[i]["title"],
    )
    if selected_nb_id != nb_id:
        st.session_state.active_notebook_id = selected_nb_id
        st.session_state.audio_path = None
        st.session_state.audio_transcript = ""
        st.session_state.flashcards = []
        st.rerun()

    nb_btn1, nb_btn2 = st.columns(2)
    if nb_btn1.button("➕ New Notebook", use_container_width=True):
        new_id = db.create_notebook(f"Notebook #{len(notebooks) + 1}")
        st.session_state.active_notebook_id = new_id
        st.rerun()
    if nb_btn2.button("🗑️ Delete", use_container_width=True, disabled=(len(notebooks) <= 1)):
        db.delete_notebook(nb_id)
        st.rerun()

    st.divider()

    # 2. AI Engine Selector (Groq API / Free No-API-Key / Ollama)
    with st.expander("⚙️ AI Engine Settings", expanded=(not st.session_state.groq_api_key)):
        provider = st.radio(
            "Select Mode",
            ["Groq API", "Free Local (No API Key)", "Ollama (Local LLM)"],
            index=["Groq API", "Free Local (No API Key)", "Ollama (Local LLM)"].index(st.session_state.provider),
        )
        st.session_state.provider = provider

        if provider == "Groq API":
            key_in = st.text_input(
                "Groq API Key",
                value=st.session_state.groq_api_key,
                type="password",
                help="Free key at console.groq.com/keys. If left blank, automatically falls back to Free Local Mode.",
            )
            st.session_state.groq_api_key = key_in

            model_choice = st.selectbox(
                "Groq Model",
                GROQ_MODELS + ["Custom..."],
                index=GROQ_MODELS.index(st.session_state.groq_model)
                if st.session_state.groq_model in GROQ_MODELS
                else len(GROQ_MODELS),
            )
            if model_choice == "Custom...":
                st.session_state.groq_model = st.text_input("Custom Model ID", value=st.session_state.groq_model)
            else:
                st.session_state.groq_model = model_choice

        elif provider == "Free Local (No API Key)":
            st.success("Running 100% Free Local Mode! Zero API key required (BM25 + Extractive AI + Edge-TTS).")

        elif provider == "Ollama (Local LLM)":
            st.session_state.ollama_url = st.text_input("Ollama URL", value=st.session_state.ollama_url)
            st.session_state.ollama_model = st.text_input("Ollama Model", value=st.session_state.ollama_model)

    st.divider()

    # 3. Add Sources (Files, URL/YouTube, Pasted Text)
    st.subheader("📥 Add Sources")
    src_tab1, src_tab2, src_tab3 = st.tabs(["Files", "URL / YT", "Paste Text"])

    with src_tab1:
        uploaded_files = st.file_uploader(
            "PDF, DOCX, TXT, MD, CSV, Audio",
            type=["pdf", "docx", "txt", "md", "csv", "json", "py", "mp3", "wav", "m4a"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files and st.button("Import Uploaded Files", use_container_width=True, type="primary"):
            existing_names = {s["name"] for s in all_sources}
            added = False
            for file in uploaded_files:
                if file.name in existing_names:
                    continue
                try:
                    with st.spinner(f"Reading {file.name}..."):
                        name, text, stype = extract_text_from_file(file, st.session_state.groq_api_key)
                    if text.strip():
                        db.add_source(nb_id, name, text, stype)
                        added = True
                    else:
                        st.warning(f"No readable text found in {file.name}.")
                except Exception as e:
                    st.error(f"{file.name}: {e}")
            if added:
                refresh_overview(db.list_sources(nb_id))
                st.rerun()

    with src_tab2:
        url_input = st.text_input("Website or YouTube URL", placeholder="https://...")
        if st.button("Import URL", use_container_width=True):
            if url_input.strip():
                try:
                    with st.spinner("Fetching content..."):
                        name, text, stype = extract_text_from_url(url_input)
                        db.add_source(nb_id, name, text, stype)
                    refresh_overview(db.list_sources(nb_id))
                    st.rerun()
                except Exception as e:
                    st.error(f"URL import failed: {e}")

    with src_tab3:
        paste_title = st.text_input("Source Title", placeholder="Lecture Notes")
        paste_body = st.text_area("Paste text here", height=120)
        if st.button("Add Pasted Source", use_container_width=True):
            if paste_body.strip():
                title = paste_title.strip() or f"Pasted Text #{len(all_sources) + 1}"
                db.add_source(nb_id, title, paste_body.strip(), "paste")
                refresh_overview(db.list_sources(nb_id))
                st.rerun()

    st.divider()

    # 4. Saved Sources Manager
    st.subheader(f"📚 Sources ({len(selected_sources)}/{len(all_sources)} active)")
    if all_sources:
        sa1, sa2 = st.columns(2)
        if sa1.button("Select All", use_container_width=True):
            db.set_all_sources_selected(nb_id, True)
            st.rerun()
        if sa2.button("Deselect All", use_container_width=True):
            db.set_all_sources_selected(nb_id, False)
            st.rerun()

        for src in all_sources:
            c1, c2 = st.columns([0.82, 0.18])
            words = len(src["content"].split())
            checked = c1.checkbox(
                f"{src['name']} ({words:,}w)",
                value=src["selected"],
                key=f"src_chk_{src['id']}",
            )
            if checked != src["selected"]:
                db.set_source_selected(src["id"], checked)
                st.rerun()
            if c2.button("✕", key=f"src_del_{src['id']}", help="Delete source"):
                db.delete_source(src["id"])
                refresh_overview(db.list_sources(nb_id))
                st.rerun()

        with st.expander("🔍 Inspect Source Text"):
            inspect_name = st.selectbox("Choose source", [s["name"] for s in all_sources])
            target = next(s for s in all_sources if s["name"] == inspect_name)
            st.text_area("Extracted Content", value=target["content"], height=200, disabled=True)
    else:
        st.caption("Upload files, paste text, or add a website/YouTube link to ground your notebook.")


# ==================== TOP HEADER: EDITABLE NOTEBOOK TITLE ====================
h_col1, h_col2 = st.columns([0.75, 0.25])
new_nb_title = h_col1.text_input("Notebook Title", value=active_nb["title"], label_visibility="collapsed")
if new_nb_title != active_nb["title"]:
    db.rename_notebook(nb_id, new_nb_title)
    st.rerun()

mode_badge = (
    f"⚡ Groq ({st.session_state.groq_model})"
    if (st.session_state.provider == "Groq API" and st.session_state.groq_api_key.strip())
    else ("🦙 Ollama Local" if st.session_state.provider == "Ollama (Local LLM)" else "🆓 Local No-API Mode")
)
h_col2.markdown(f"<div style='text-align:right;padding-top:0.5rem;opacity:0.85;'>{mode_badge}</div>", unsafe_allow_html=True)

# ==================== MAIN 2-PANE WORKSPACE: CHAT + STUDIO ====================
chat_col, studio_col = st.columns([1.4, 1.0], gap="large")

# -------------------- CENTER PANE: NOTEBOOK GUIDE & GROUNDED CHAT --------------------
with chat_col:
    ch_head, ch_btn1, ch_btn2 = st.columns([0.55, 0.23, 0.22])
    ch_head.subheader("💬 Chat")
    if ch_btn1.button("🔄 Refresh Guide", use_container_width=True):
        refresh_overview(all_sources)
        st.rerun()
    if ch_btn2.button("🧹 Clear Chat", use_container_width=True):
        db.clear_messages(nb_id)
        st.rerun()

    # Notebook Guide Card
    overview = active_nb.get("overview")
    if overview:
        topics_html = "".join(f'<span class="topic-pill">{t}</span>' for t in overview.get("topics", []))
        st.markdown(
            f"""<div class="overview-card">
            <strong>✨ Notebook Guide</strong> ({len(selected_sources)} source{"s" if len(selected_sources) != 1 else ""})<br/>
            <div style="margin-top:0.4rem;">{overview.get("summary", "")}</div>
            <div>{topics_html}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        questions = overview.get("questions", [])
        if questions:
            st.caption("Suggested questions:")
            for q_idx, q in enumerate(questions):
                if st.button(f"💡 {q}", key=f"sug_q_{nb_id}_{q_idx}"):
                    st.session_state.pending_prompt = q
                    st.rerun()

    # Chat History
    messages = db.list_messages(nb_id)
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if st.button("📌 Save to note", key=f"save_msg_{msg['id']}"):
                    db.add_note(nb_id, f"Saved Response #{msg['id']}", msg["content"], "Chat Note")
                    st.toast("Saved to Studio Notes!")
                    st.rerun()

    # Chat Input
    user_prompt = st.chat_input("Ask anything about your selected sources...")
    if st.session_state.pending_prompt:
        user_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_prompt:
        db.add_message(nb_id, "user", user_prompt)
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching & grounding answer in sources..."):
                try:
                    reply = ask_grounded_question(
                        query=user_prompt,
                        sources=selected_sources,
                        chat_history=messages,
                        provider=st.session_state.provider,
                        api_key=st.session_state.groq_api_key,
                        model=active_model_name(),
                        ollama_url=st.session_state.ollama_url,
                    )
                except Exception as e:
                    reply = f"❌ Error calling {st.session_state.provider}: {e}"
            st.markdown(reply)

        db.add_message(nb_id, "assistant", reply)
        st.rerun()


# -------------------- RIGHT PANE: STUDIO (AUDIO, GUIDES, FLASHCARDS, NOTES) --------------------
with studio_col:
    st.subheader("🎛️ Studio")

    # 1. Audio Overview (2-Host Deep Dive Podcast)
    with st.container(border=True):
        st.markdown("#### 🎧 Audio Overview")
        st.caption("Two-host AI Deep Dive conversation (Alex & Maya) — works with or without an API key!")
        focus_input = st.text_input(
            "Customize focus (optional)",
            placeholder="e.g., Focus on exam topics or key arguments...",
            key="audio_focus",
        )
        if st.button("🎙️ Generate Deep Dive Audio", use_container_width=True, type="primary"):
            if not selected_sources:
                st.warning("Select at least one source first.")
            else:
                try:
                    with st.spinner("Writing podcast script & synthesizing neural voices..."):
                        mp3_path, transcript = generate_audio_overview(
                            sources=selected_sources,
                            focus_topic=focus_input,
                            provider=st.session_state.provider,
                            api_key=st.session_state.groq_api_key,
                            model=active_model_name(),
                            ollama_url=st.session_state.ollama_url,
                        )
                        st.session_state.audio_path = mp3_path
                        st.session_state.audio_transcript = transcript
                except Exception as e:
                    st.error(f"Audio Overview failed: {e}")

        if st.session_state.audio_path and os.path.exists(st.session_state.audio_path):
            st.audio(st.session_state.audio_path, format="audio/mp3")
            with open(st.session_state.audio_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Podcast (.mp3)",
                    data=f,
                    file_name="deep_dive_audio_overview.mp3",
                    mime="audio/mp3",
                    use_container_width=True,
                )
            with st.expander("View Podcast Transcript"):
                st.markdown(st.session_state.audio_transcript)

    # 2. Studio Generators (Study Guide, Briefing, FAQ, Timeline, Mind Map, Flashcards)
    with st.container(border=True):
        st.markdown("#### ✨ Studio Generators")
        g1, g2 = st.columns(2)
        guide_choice = None
        if g1.button("📚 Study Guide", use_container_width=True):
            guide_choice = "Study Guide"
        if g2.button("📋 Briefing Doc", use_container_width=True):
            guide_choice = "Briefing Doc"
        if g1.button("❓ FAQ", use_container_width=True):
            guide_choice = "FAQ"
        if g2.button("⏳ Timeline", use_container_width=True):
            guide_choice = "Timeline"
        if g1.button("🧠 Mind Map", use_container_width=True):
            guide_choice = "Mind Map"
        if g2.button("🃏 Flashcards", use_container_width=True):
            if not selected_sources:
                st.warning("Select at least one source first.")
            else:
                with st.spinner("Generating Flashcards..."):
                    st.session_state.flashcards = generate_flashcards(
                        sources=selected_sources,
                        provider=st.session_state.provider,
                        api_key=st.session_state.groq_api_key,
                        model=active_model_name(),
                        ollama_url=st.session_state.ollama_url,
                    )
                    st.session_state.fc_index = 0
                    st.session_state.fc_show_answer = False

        if guide_choice:
            if not selected_sources:
                st.warning("Select at least one source first.")
            else:
                try:
                    with st.spinner(f"Generating {guide_choice}..."):
                        artifact = generate_studio_artifact(
                            artifact_type=guide_choice,
                            sources=selected_sources,
                            provider=st.session_state.provider,
                            api_key=st.session_state.groq_api_key,
                            model=active_model_name(),
                            ollama_url=st.session_state.ollama_url,
                        )
                        db.add_note(nb_id, guide_choice, artifact, guide_choice)
                        st.rerun()
                except Exception as e:
                    st.error(f"Generation failed: {e}")

        # Interactive Flashcard Deck
        if st.session_state.flashcards:
            cards = st.session_state.flashcards
            idx = st.session_state.fc_index % len(cards)
            card = cards[idx]
            st.markdown(f"**Flashcard {idx + 1} / {len(cards)}**")
            st.markdown(
                f'<div class="flashcard-box"><strong>Q:</strong> {card["question"]}</div>',
                unsafe_allow_html=True,
            )
            if st.session_state.fc_show_answer:
                st.info(f"**A:** {card['answer']}")

            fc1, fc2, fc3 = st.columns(3)
            if fc1.button("⬅️ Prev", use_container_width=True):
                st.session_state.fc_index = (idx - 1) % len(cards)
                st.session_state.fc_show_answer = False
                st.rerun()
            if fc2.button("👁️ Flip", use_container_width=True):
                st.session_state.fc_show_answer = not st.session_state.fc_show_answer
                st.rerun()
            if fc3.button("Next ➡️", use_container_width=True):
                st.session_state.fc_index = (idx + 1) % len(cards)
                st.session_state.fc_show_answer = False
                st.rerun()

    # 3. Saved Notes & Artifacts Workspace
    notes = db.list_notes(nb_id)
    with st.container(border=True):
        nh1, nh2 = st.columns([0.65, 0.35])
        nh1.markdown(f"#### 📝 Notes ({len(notes)})")
        if nh2.button("+ New Note", use_container_width=True):
            db.add_note(nb_id, f"Note #{len(notes) + 1}", "", "Note")
            st.rerun()

        if not notes:
            st.caption("Save chat answers, generate Studio guides, or click '+ New Note'.")

        for n_idx, note in enumerate(notes):
            with st.expander(f"{note['title']}", expanded=(n_idx == 0)):
                new_t = st.text_input("Title", value=note["title"], key=f"nt_{note['id']}")
                new_b = st.text_area("Content", value=note["content"], height=180, key=f"nb_{note['id']}")
                if new_t != note["title"] or new_b != note["content"]:
                    db.update_note(note["id"], new_t, new_b)

                b1, b2, b3 = st.columns(3)
                b1.download_button(
                    "⬇️ .md",
                    data=f"# {new_t}\n\n{new_b}",
                    file_name=f"{new_t.lower().replace(' ', '_')}.md",
                    mime="text/markdown",
                    key=f"dl_{note['id']}",
                    use_container_width=True,
                )
                if b2.button("📥 To Source", key=f"tosrc_{note['id']}", use_container_width=True):
                    if new_b.strip():
                        db.add_source(nb_id, f"Note: {new_t}", new_b, "note")
                        refresh_overview(db.list_sources(nb_id))
                        st.toast("Converted note into a Source!")
                        st.rerun()
                if b3.button("🗑️ Delete", key=f"del_{note['id']}", use_container_width=True):
                    db.delete_note(note["id"])
                    st.rerun()
