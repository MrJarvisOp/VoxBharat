import os
import uuid
import streamlit as st

from src.rag_llm import (
    CHUNKS_PATH,
    generate_grounded_answer,
    get_available_schemes,
)
from src.voice import VOICE_OPTIONS, run_voice_rag

UPLOAD_DIR = "outputs/uploads"
REPLY_DIR = "outputs/replies"

st.set_page_config(
    page_title="VoxBharat — Vernacular Civic Voice RAG",
    page_icon="🎙️",
    layout="centered",
)

st.title("VoxBharat")
st.caption(
    "Low-latency vernacular voice & text RAG assistant for government welfare schemes"
)

if not CHUNKS_PATH.exists():
    st.warning(
        "Chunk store not found. Run `python -m src.ingest` first to index scheme PDFs."
    )

available_schemes = get_available_schemes()
scheme_choices = ["All Schemes"] + available_schemes

with st.sidebar:
    st.header("Retrieval & Voice Settings")
    selected_scheme_label = st.selectbox("Target Scheme", options=scheme_choices, index=0)
    selected_scheme = (
        None if selected_scheme_label == "All Schemes" else selected_scheme_label
    )

    top_k = st.slider("Retrieved chunks (top_k)", min_value=1, max_value=8, value=4)

    selected_voice_label = st.selectbox(
        "TTS Voice",
        options=list(VOICE_OPTIONS.keys()),
        index=0,
    )
    selected_voice = VOICE_OPTIONS[selected_voice_label]


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    st.subheader("Sources")
    for src in sources:
        scheme_tag = src.get("scheme", "Scheme")
        doc_name = src.get("source", "unknown")
        page_num = src.get("page", "?")
        st.markdown(f"- **[{scheme_tag}] {doc_name}** — Page `{page_num}`")


tab_text, tab_voice = st.tabs(["Text Query", "Voice Query"])

with tab_text:
    query = st.text_area(
        "Ask a question in Hindi, Hinglish, or English",
        placeholder="Example: PM Kisan yojana ke liye kaunse kisan patra hain?",
        height=100,
    )

    if st.button("Get Grounded Answer", type="primary"):
        if not query.strip():
            st.error("Please enter a question first.")
        else:
            with st.spinner("Retrieving relevant sections and generating answer..."):
                result = generate_grounded_answer(
                    query=query.strip(),
                    top_k=top_k,
                    scheme=selected_scheme,
                )

            st.subheader("Answer")
            st.write(result["answer"])
            render_sources(result["sources"])

with tab_voice:
    st.markdown("Record directly from your microphone **or** upload an audio file:")
    recorded_audio = st.audio_input("Record your question")
    uploaded_audio = st.file_uploader(
        "Or upload an audio question (.mp3, .wav, .m4a, .ogg)",
        type=["mp3", "wav", "m4a", "ogg"],
    )

    active_audio = recorded_audio or uploaded_audio

    if st.button("Run Voice RAG", type="primary"):
        if active_audio is None:
            st.error("Please record or upload an audio question first.")
        else:
            os.makedirs(UPLOAD_DIR, exist_ok=True)
            os.makedirs(REPLY_DIR, exist_ok=True)

            req_id = uuid.uuid4().hex[:8]
            raw_name = getattr(active_audio, "name", "recorded_query.wav") or "recorded_query.wav"
            ext = os.path.splitext(raw_name)[1] or ".wav"
            in_path = os.path.join(UPLOAD_DIR, f"ui_query_{req_id}{ext}")
            out_path = os.path.join(REPLY_DIR, f"ui_reply_{req_id}.mp3")

            with open(in_path, "wb") as f:
                f.write(active_audio.getbuffer())

            with st.spinner(
                "Transcribing audio, retrieving context, and synthesizing Hindi voice..."
            ):
                result = run_voice_rag(
                    input_audio_path=in_path,
                    output_audio_path=out_path,
                    scheme=selected_scheme,
                    top_k=top_k,
                    voice=selected_voice,
                )

            st.subheader("Transcribed Query")
            st.write(result["transcribed_query"])

            st.subheader("Grounded Answer")
            st.write(result["answer"])

            if os.path.exists(result["audio_output"]):
                st.subheader("Voice Reply")
                st.audio(result["audio_output"], format="audio/mp3")

            render_sources(result["sources"])