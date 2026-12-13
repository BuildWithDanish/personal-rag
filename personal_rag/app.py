from pathlib import Path

import streamlit as st

from personal_rag.chat import PersonalRAGChat
from personal_rag.config import DOCS_DIR, LLM_MODEL, EMBED_MODEL
from personal_rag import ingest


# Page configuration
st.set_page_config(
    page_title="PersonalRAG",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="auto",
)

# Custom CSS for clean badges, responsive layout, and ChatGPT/Claude-inspired polish
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
        max-width: 820px;
    }
    .source-pill {
        display: inline-block;
        background-color: rgba(128, 128, 128, 0.14);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 999px;
        padding: 3px 11px;
        margin: 4px 6px 2px 0;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .route-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
        margin-bottom: 6px;
    }
    .route-search {
        background-color: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }
    .route-chat {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    div[class*="st-key-user-bubble-"] {
        width: fit-content;
        max-width: min(78%, 44rem);
        margin-left: auto;
        padding: 0.72rem 1rem 1.5rem 1rem;
        background-color: rgba(128, 128, 128, 0.2);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 1.2rem;
    }
    div[class*="st-key-user-bubble-"] p:last-child {
        margin-bottom: 0;
    }
    .st-key-chat-prompt textarea {
        min-height: 0.8rem;
        padding: 0.25rem 1rem;
        border-radius: 1.8rem;
        border-color: rgba(128, 128, 128, 0.28);
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.07);
    }
    .st-key-chat-prompt textarea:focus {
        border-color: var(--primary-color);
        box-shadow: 0 0 0 1px var(--primary-color);
    }
    .st-key-chat-prompt button {
        border-radius: 50%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def run_reingestion():
    """Run Phase 1 ingestion pipeline and reload the chat retriever."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    with st.status("Indexing documents into ChromaDB...", expanded=True) as status:
        try:
            st.write("• Scanning `data/docs/` and embedding chunks...")
            # Preserve existing chat history across retriever reload
            current_bot = st.session_state.get("bot")
            old_history = current_bot.chat_history if current_bot is not None else []

            # Release old ChromaDB connection before rebuilding DB_DIR
            if current_bot is not None:
                del st.session_state.bot
            st.session_state.bot = None

            indexed_chunks = ingest.main()

            st.write("• Reloading vector retriever...")
            st.session_state.bot = PersonalRAGChat()
            st.session_state.bot.chat_history = old_history

            status.update(
                label=f"Vector DB refreshed with {indexed_chunks} chunks!",
                state="complete",
                expanded=False,
            )
            st.toast("Documents embedded and stored successfully!", icon="✅")
        except Exception as e:
            status.update(label="Indexing failed", state="error", expanded=True)
            st.error(f"Error during ingestion: {e}")


def render_sources_and_badge(route: str, sources: list[str]):
    """Render route indicator and source citation pills cleanly."""
    if route == "SEARCH":
        st.markdown('<span class="route-badge route-search">🔍 Document Search</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="route-badge route-chat">💬 Direct Chat</span>', unsafe_allow_html=True)

    if sources:
        pills_html = "".join(f'<span class="source-pill">📄 {src}</span>' for src in sources)
        st.markdown(f"<div style='margin-top: 6px;'>{pills_html}</div>", unsafe_allow_html=True)


def render_user_message(content: str, message_index: int):
    """Render a compact user bubble aligned to the right."""
    with st.container(key=f"user-bubble-{message_index}"):
        st.markdown(content)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "bot" not in st.session_state:
    try:
        st.session_state.bot = PersonalRAGChat()
    except FileNotFoundError:
        st.session_state.bot = None


# Sidebar: Upload docs, inspect indexed files, and clear chat
with st.sidebar:
    st.title("PersonalRAG")
    st.caption("Private, local-first AI assistant powered by your personal documents.")

    st.divider()
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Add PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded_files:
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        saved_names = []
        for uf in uploaded_files:
            filename = Path(uf.name).name
            dest = DOCS_DIR / filename
            try:
                dest.write_bytes(uf.getbuffer())
            except OSError as e:
                st.error(f"Could not save `{filename}`: {e}")
                continue
            saved_names.append(filename)
        if saved_names:
            st.info(
                f"Saved {len(saved_names)} file(s) to `data/docs/`. "
                "Click **Refresh Docs** to embed them."
            )
    if st.button("🔄 Refresh Docs", help="Embed and store new or updated files from data/docs/", use_container_width=True):
            run_reingestion()

    st.divider()

    st.subheader("📁 Files in data/docs/")
    if DOCS_DIR.exists():
        files = [f.name for f in sorted(DOCS_DIR.iterdir()) if f.is_file() and not f.name.startswith(".")]
        if files:
            for f in files:
                st.markdown(f"- `{f}`")
        else:
            st.caption("No files found in `data/docs/`.")

    st.divider()
    st.subheader("⚙️ Local Stack")
    st.markdown(f"- **LLM:** `{LLM_MODEL}`")
    st.markdown(f"- **Embeddings:** `{EMBED_MODEL}`")
    st.markdown("- **Vector DB:** `ChromaDB (Local)`")

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        if st.session_state.bot:
            st.session_state.bot.chat_history = []
        st.rerun()


# Top Header Bar with Refresh / Re-index Button
header_col, refresh_col = st.columns([3, 1.3], vertical_alignment="center")
with header_col:
    st.markdown("###  PersonalRAG")
    st.caption("Ask anything about your resume, projects, skills, or notes — 100% offline.")

# Guardrail if Vector DB hasn't been created yet
if st.session_state.bot is None:
    st.warning("Vector DB is empty or not initialized yet. Upload files in the sidebar or place them in `data/docs/`, then click **🔄 Refresh Docs** above.")
    st.stop()


# Empty-State Starter Prompts
if not st.session_state.messages:
    st.markdown("#### Try asking:")
    col1, col2 = st.columns(2)
    sample_prompts = [
        "What are my key technical skills?",
        "Summarize my projects from my resume.",
        "Write a short interview intro based on my background.",
        "Hi! What can you help me with?",
    ]
    for idx, sample in enumerate(sample_prompts):
        target_col = col1 if idx % 2 == 0 else col2
        if target_col.button(sample, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_prompt = sample
            st.rerun()


# Render existing chat history
for message_index, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        render_user_message(msg["content"], message_index)
    else:
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            st.caption("PersonalRAG")
            render_sources_and_badge(msg.get("route", "CHAT"), msg.get("sources", []))
            st.markdown(msg["content"])


# Accept user input (either from chat box or starter prompt button)
user_prompt = st.chat_input(
    "Ask a question about your documents...",
    key="chat-prompt",
)
if st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_prompt:
    # 1. Display & store user message
    message_index = len(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    render_user_message(user_prompt, message_index)

    # 2. Assistant response with Claude/ChatGPT-style live thinking/searching status
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.caption("PersonalRAG")
        route = "CHAT"
        sources = []

        status_box = st.status("Thinking...", expanded=True)
        badge_placeholder = st.empty()
        answer_placeholder = st.empty()
        sources_placeholder = st.empty()

        full_response = ""

        for event in st.session_state.bot.ask_events(user_prompt):
            etype = event["type"]

            if etype == "status":
                step_text = event["text"]
                status_box.update(label=step_text, state="running")
                status_box.write(f"• {step_text}")

            elif etype == "meta":
                route = event["route"]
                sources = event["sources"]

                if route == "SEARCH":
                    summary = f"Searched documents ({len(sources)} source{'s' if len(sources) != 1 else ''})"
                    badge_placeholder.markdown(
                        '<span class="route-badge route-search">🔍 Document Search</span>',
                        unsafe_allow_html=True,
                    )
                else:
                    summary = "Answered directly without document search"
                    badge_placeholder.markdown(
                        '<span class="route-badge route-chat">💬 Direct Chat</span>',
                        unsafe_allow_html=True,
                    )
                status_box.update(label=summary, state="complete", expanded=False)

            elif etype == "token":
                full_response += event["text"]
                answer_placeholder.markdown(full_response + "▌")

        answer_placeholder.markdown(full_response)

        if sources:
            pills_html = "".join(f'<span class="source-pill">📄 {src}</span>' for src in sources)
            sources_placeholder.markdown(f"<div style='margin-top: 6px;'>{pills_html}</div>", unsafe_allow_html=True)

    # 3. Save assistant message to session history
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "route": route,
        "sources": sources,
    })