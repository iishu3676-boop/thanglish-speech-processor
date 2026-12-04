
import streamlit as st
import os

from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from postprocessing import (
    transcribe_audio,
    clean_thanglish,
    thanglish_to_speech_script,
    generate_speech_mp3
)

load_dotenv()

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Thanglish Speech Processing Agent",
    page_icon="🎙️",
    layout="wide"
)

# --------------------------------
# PURPLE UI DESIGN
# --------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #32106b,
        #55239a,
        #27124e
    );
}

section[data-testid="stSidebar"] {
    background-color: #211b4d;
}

.stButton > button {
    background-color: #b77aff;
    color: white;
    border-radius: 12px;
    border: none;
    font-weight: bold;
}

.stDownloadButton > button {
    background-color: #8d50d9;
    color: white;
    border-radius: 10px;
}

h1, h2, h3, p, label {
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# SIDEBAR SETTINGS
# --------------------------------

st.sidebar.title("Settings")

temperature = st.sidebar.slider(
    "Temperature",
    0.0, 1.0, 0.2
)

max_tokens = st.sidebar.slider(
    "Max tokens",
    256, 4096, 2048
)

top_p = st.sidebar.slider(
    "Top-P",
    0.1, 1.0, 0.9
)

speaker = st.sidebar.selectbox(
    "Tamil Voice",
    ["ishita", "shubh"],
    format_func=lambda x: (
        "Female Voice" if x == "ishita"
        else "Male Voice"
    )
)

pace = st.sidebar.slider(
    "Speech Speed",
    0.5, 2.0, 1.0
)

st.sidebar.divider()

if os.getenv("GROQ_API_KEY"):
    st.sidebar.success("Groq API Configured")
else:
    st.sidebar.error("Groq API Missing")

if os.getenv("SARVAM_API_KEY"):
    st.sidebar.success("Sarvam API Configured")
else:
    st.sidebar.error("Sarvam API Missing")


# --------------------------------
# MAIN PAGE
# --------------------------------

st.title("🎙️ Thanglish Speech Processing Agent")

st.write(
    "Convert Tamil-English speech into "
    "Thanglish text and natural spoken audio."
)

st.divider()


# --------------------------------
# SESSION STATE
# --------------------------------

defaults = {
    "raw_text": "",
    "final_text": "",
    "speech_text": "",
    "audio_bytes": None,
    "txt_path": "",
    "mp3_path": ""
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------
# AUDIO INPUT
# --------------------------------

st.subheader("1. Record Your Voice")

recorded_audio = st.audio_input(
    "Record Tamil-English Speech"
)

st.subheader("2. Upload Audio")

uploaded_audio = st.file_uploader(
    "Choose an audio file",
    type=[
        "wav",
        "mp3",
        "m4a",
        "ogg",
        "flac"
    ]
)

audio_file = (
    recorded_audio
    if recorded_audio is not None
    else uploaded_audio
)

context = st.text_input(
    "Context (Optional)",
    placeholder="Example: Office conversation"
)


# --------------------------------
# SAVE BOTH OUTPUT FILES
# --------------------------------

def save_outputs(thanglish, audio_bytes):

    folder = Path("transcripts")
    folder.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    txt_path = folder / (
        f"thanglish_{timestamp}.txt"
    )

    mp3_path = folder / (
        f"thanglish_{timestamp}.mp3"
    )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(thanglish)

    with open(mp3_path, "wb") as f:
        f.write(audio_bytes)

    return str(txt_path), str(mp3_path)


# --------------------------------
# COMPLETE PROCESSING
# --------------------------------

def process_audio(audio):

    with st.spinner("Step 1: Transcribing audio..."):

        raw = transcribe_audio(audio)

    st.session_state.raw_text = raw

    with st.spinner("Step 2: Correcting Thanglish..."):

        cleaned = clean_thanglish(
            raw,
            context,
            temperature,
            max_tokens,
            top_p
        )

    st.session_state.final_text = cleaned

    with st.spinner("Step 3: Preparing Tamil speech..."):

        speech_text = thanglish_to_speech_script(
            cleaned
        )

    st.session_state.speech_text = speech_text

    with st.spinner("Step 4: Generating MP3 audio..."):

        audio_bytes = generate_speech_mp3(
            speech_text,
            speaker=speaker,
            pace=pace
        )

    st.session_state.audio_bytes = audio_bytes

    with st.spinner("Step 5: Saving TXT and MP3..."):

        txt_path, mp3_path = save_outputs(
            cleaned,
            audio_bytes
        )

    st.session_state.txt_path = txt_path
    st.session_state.mp3_path = mp3_path


# --------------------------------
# PROCESS BUTTON
# --------------------------------

if st.button(
    "🎙️ Transcribe and Generate Audio",
    use_container_width=True
):

    if not os.getenv("GROQ_API_KEY"):
        st.error("Add GROQ_API_KEY to your .env file.")

    elif not os.getenv("SARVAM_API_KEY"):
        st.error("Add SARVAM_API_KEY to your .env file.")

    elif audio_file is None:
        st.warning("Please record or upload audio.")

    else:

        try:
            process_audio(audio_file)

            st.success(
                "Thanglish transcript and MP3 generated successfully!"
            )

        except Exception as e:
            st.error(f"Processing failed: {e}")


# --------------------------------
# DISPLAY RESULTS
# --------------------------------

if st.session_state.final_text:

    st.divider()

    st.subheader("3. Original Transcript")

    st.text_area(
        "Whisper Transcript",
        value=st.session_state.raw_text,
        height=120,
        disabled=True
    )

    st.subheader("4. Corrected Thanglish Transcript")

    edited_text = st.text_area(
        "Edit your Thanglish transcript",
        value=st.session_state.final_text,
        height=180,
        key="edited_thanglish"
    )

    st.subheader("5. Audio-ready Tamil-English Script")

    st.text_area(
        "Internal speech script",
        value=st.session_state.speech_text,
        height=120,
        disabled=True
    )

    st.divider()

    st.subheader("6. Generated Thanglish Audio")

    if st.session_state.audio_bytes:

        st.audio(
            st.session_state.audio_bytes,
            format="audio/mp3"
        )

    # Regenerate if user edits text
    if st.button(
        "🔄 Update Audio and Save Both Files",
        use_container_width=True
    ):

        try:

            with st.spinner("Updating transcript and audio..."):

                new_speech_text = thanglish_to_speech_script(
                    edited_text
                )

                new_audio = generate_speech_mp3(
                    new_speech_text,
                    speaker=speaker,
                    pace=pace
                )

                txt_path, mp3_path = save_outputs(
                    edited_text,
                    new_audio
                )

                st.session_state.final_text = edited_text
                st.session_state.speech_text = new_speech_text
                st.session_state.audio_bytes = new_audio
                st.session_state.txt_path = txt_path
                st.session_state.mp3_path = mp3_path

            st.success("Updated transcript and audio saved!")

        except Exception as e:
            st.error(f"Update failed: {e}")

    st.divider()

    st.subheader("7. Download Your Files")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="⬇️ Download Thanglish TXT",
            data=edited_text,
            file_name="thanglish_transcript.txt",
            mime="text/plain",
            use_container_width=True
        )

    with col2:

        st.download_button(
            label="⬇️ Download Thanglish MP3",
            data=st.session_state.audio_bytes,
            file_name="thanglish_audio.mp3",
            mime="audio/mpeg",
            use_container_width=True
        )

    st.divider()

    st.success("Files saved in your transcripts folder.")

    st.write("TXT:", st.session_state.txt_path)
    st.write("MP3:", st.session_state.mp3_path)
