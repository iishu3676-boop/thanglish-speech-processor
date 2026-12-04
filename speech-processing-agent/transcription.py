import os
import tempfile
from groq import Groq

def transcribe_audio(uploaded_file):
    """Transcribe uploaded MP3 via Groq Whisper. Returns text."""
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    # The SDK expects a file-like object; ensure a usable filename.
    name = uploaded_file.name if getattr(uploaded_file, "name", None) else "audio.mp3"
    uploaded_file.seek(0)
    result = client.audio.transcriptions.create(
        file=(name, uploaded_file.getvalue()),
        model=os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo"),
        response_format="text",
        temperature=0.0,
    )
    return result if isinstance(result, str) else getattr(result, "text", str(result))
