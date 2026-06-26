"""
AI Meeting Assistant — Streamlit UI

This file is a UI layer only. All real work (audio processing, transcription,
summarization, extraction, RAG) lives in your existing Core/ and utils/ modules
and is reused as-is via run_pipeline().
"""

import os
import tempfile
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input
from Core.transcribes import transcribe_all
from Core.summarize import summarize, generate_title
from Core.extractor import extract_action_items, extract_decisions, extract_questions
from Core.Rag_engine import build_rag_chain, ask_question

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Meeting Assistant",
    page_icon="🗒️",
    layout="wide",
)

# ── Minimal custom styling ───────────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; }
    .stat-card {
        background: #f7f7f9;
        border: 1px solid #e6e6e9;
        border-radius: 10px;
        padding: 14px 18px;
        text-align: center;
    }
    .stat-card .num { font-size: 1.6rem; font-weight: 700; }
    .stat-card .label { font-size: 0.8rem; color: #666; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state defaults ───────────────────────────────────────────────
defaults = {
    "result": None,        # dict returned by run_pipeline()
    "chat_history": [],    # list of (question, answer) tuples
    "processing": False,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ── Pipeline runner (mirrors cli.py's run_pipeline, staged for UI feedback) ─
def run_pipeline_with_progress(source: str, language: str) -> dict:
    progress = st.progress(0, text="Starting...")

    progress.progress(10, text="Processing audio/video input...")
    chunks = process_input(source)
    if not chunks:
        raise ValueError("No audio could be extracted from this source.")

    progress.progress(30, text="Transcribing audio (this can take a while)...")
    transcript = transcribe_all(chunks, language=language)
    if not transcript or not transcript.strip():
        raise ValueError("Transcription returned no text.")

    progress.progress(55, text="Generating title and summary...")
    title = generate_title(transcript)
    summary = summarize(transcript)

    progress.progress(70, text="Extracting action items, decisions, questions...")
    action_items = extract_action_items(transcript)
    decisions = extract_decisions(transcript)
    questions = extract_questions(transcript)

    progress.progress(90, text="Building chat index (RAG)...")
    rag_chain = build_rag_chain(transcript)

    progress.progress(100, text="Done.")
    progress.empty()

    return {
        "title": title,
        "summary": summary,
        "transcript": transcript,
        "action_items": action_items,
        "decisions": decisions,
        "questions": questions,
        "rag_chain": rag_chain,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


# ── Export helpers ───────────────────────────────────────────────────────
def build_txt_export(result: dict) -> str:
    parts = [
        f"MEETING NOTES — {result['title']}",
        f"Generated: {result['generated_at']}",
        "=" * 60,
        "\nSUMMARY\n" + "-" * 30,
        result["summary"],
        "\nACTION ITEMS\n" + "-" * 30,
        result["action_items"],
        "\nDECISIONS\n" + "-" * 30,
        result["decisions"],
        "\nOPEN QUESTIONS\n" + "-" * 30,
        result["questions"],
        "\nFULL TRANSCRIPT\n" + "-" * 30,
        result["transcript"],
    ]
    return "\n\n".join(str(p) for p in parts)


def build_pdf_export(result: dict) -> bytes:
    # Local import keeps the PDF dependency optional until actually needed.
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    def section(heading, body):
        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(0, 8, heading)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, str(body) if body else "—")
        pdf.ln(2)

    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, result["title"])
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.multi_cell(0, 6, f"Generated: {result['generated_at']}")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    section("Summary", result["summary"])
    section("Action Items", result["action_items"])
    section("Decisions", result["decisions"])
    section("Open Questions", result["questions"])
    section("Transcript", result["transcript"])

    return bytes(pdf.output(dest="S"))


# ── Sidebar: input controls ──────────────────────────────────────────────
with st.sidebar:
    st.title("🗒️ Meeting Assistant")
    st.caption("Local Whisper transcription + Gemini summarization + RAG chat")

    st.subheader("1. Provide a meeting")
    source_type = st.radio("Source type", ["YouTube URL", "Upload file"], horizontal=False)

    source = None
    uploaded_file = None

    if source_type == "YouTube URL":
        source = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    else:
        uploaded_file = st.file_uploader(
            "Upload audio or video file",
            type=["mp3", "wav", "m4a", "mp4", "mov", "mkv"],
        )

    language = st.selectbox(
        "Audio language",
        ["english", "hindi"],
        help="Hindi audio is automatically translated to English during transcription.",
    )

    st.divider()
    run_clicked = st.button("Process meeting", type="primary", use_container_width=True)

    if st.session_state.result:
        st.divider()
        if st.button("Clear results", use_container_width=True):
            st.session_state.result = None
            st.session_state.chat_history = []
            st.rerun()

# ── Handle "Process meeting" click ───────────────────────────────────────
if run_clicked:
    # Resolve source: either the YouTube URL text, or a saved temp path for uploads
    resolved_source = None

    if source_type == "YouTube URL":
        if not source or not source.strip():
            st.sidebar.error("Please paste a YouTube URL.")
        else:
            resolved_source = source.strip()
    else:
        if uploaded_file is None:
            st.sidebar.error("Please upload a file.")
        else:
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getbuffer())
                resolved_source = tmp.name

    if resolved_source:
        try:
            with st.spinner("Working through the pipeline..."):
                st.session_state.result = run_pipeline_with_progress(resolved_source, language)
                st.session_state.chat_history = []
            st.toast("Meeting processed successfully.", icon="✅")
        except Exception as e:
            st.sidebar.error(f"Pipeline failed: {e}")
        finally:
            # Clean up temp upload file
            if source_type == "Upload file" and resolved_source and os.path.exists(resolved_source):
                os.remove(resolved_source)

# ── Main area ─────────────────────────────────────────────────────────────
result = st.session_state.result

if result is None:
    st.markdown("## Welcome 👋")
    st.write(
        "Add a YouTube URL or upload a file in the sidebar, then click "
        "**Process meeting** to get a transcript, summary, action items, "
        "decisions, and a chat interface for follow-up questions."
    )
    st.info("Processing time depends on audio length and your hardware (local Whisper runs on CPU/GPU).")

else:
    st.markdown(f"## {result['title']}")
    st.caption(f"Generated {result['generated_at']}")

    # Quick stat row
    word_count = len(result["transcript"].split())
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="stat-card"><div class="num">{word_count}</div>'
            f'<div class="label">transcript words</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        action_count = result["action_items"].count("\n") + 1 if result["action_items"] else 0
        st.markdown(
            f'<div class="stat-card"><div class="num">{action_count}</div>'
            f'<div class="label">action items</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        decision_count = result["decisions"].count("\n") + 1 if result["decisions"] else 0
        st.markdown(
            f'<div class="stat-card"><div class="num">{decision_count}</div>'
            f'<div class="label">decisions</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")

    tabs = st.tabs(["📋 Summary", "✅ Action Items", "📌 Decisions", "❓ Questions", "📝 Transcript", "💬 Chat"])

    with tabs[0]:
        st.write(result["summary"])

    with tabs[1]:
        st.write(result["action_items"])

    with tabs[2]:
        st.write(result["decisions"])

    with tabs[3]:
        st.write(result["questions"])

    with tabs[4]:
        st.text_area("Full transcript", result["transcript"], height=400)

    with tabs[5]:
        st.caption("Ask anything about this meeting — answers are grounded in the transcript via RAG.")

        for q, a in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"):
                st.write(a)

        question = st.chat_input("Ask a question about this meeting...")
        if question:
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = ask_question(result["rag_chain"], question)
                    except Exception as e:
                        answer = f"Sorry, I couldn't answer that: {e}"
                    st.write(answer)
            st.session_state.chat_history.append((question, answer))

    # ── Export ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Export")
    ecol1, ecol2 = st.columns(2)

    with ecol1:
        st.download_button(
            "Download as TXT",
            data=build_txt_export(result),
            file_name=f"{result['title'][:40].strip().replace(' ', '_') or 'meeting'}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with ecol2:
        try:
            pdf_bytes = build_pdf_export(result)
            st.download_button(
                "Download as PDF",
                data=pdf_bytes,
                file_name=f"{result['title'][:40].strip().replace(' ', '_') or 'meeting'}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as e:
            st.warning(f"PDF export unavailable: {e}")