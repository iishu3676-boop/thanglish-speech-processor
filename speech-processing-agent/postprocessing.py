
import os
import base64
import requests

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

# ==========================================
# CONFIGURATION
# ==========================================

GROQ_MODEL = os.getenv(
    "GROQ_CHAT_MODEL",
    "qwen/qwen3.8-27b"
)

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")


def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY missing in .env")

    return Groq(api_key=api_key)


# ==========================================
# 1. AUDIO TRANSCRIPTION
# ==========================================

def transcribe_audio(audio_file):

    client = get_groq_client()

    allowed_formats = (
        ".wav", ".mp3", ".m4a", ".ogg", ".flac"
    )

    filename = audio_file.name.lower()

    if not filename.endswith(allowed_formats):
        raise ValueError("Unsupported audio format")

    audio_bytes = audio_file.getvalue()

    if not audio_bytes:
        raise ValueError("Audio file is empty")

    if len(audio_bytes) > 25 * 1024 * 1024:
        raise ValueError("Audio file exceeds 25 MB")

    result = client.audio.transcriptions.create(
        file=(audio_file.name, audio_bytes),
        model="whisper-large-v3",
        response_format="json",
        temperature=0.0
    )

    return result.text.strip()


# ==========================================
# 2. TAMIL TO THANGLISH CONVERSION
# ==========================================

def clean_thanglish(
    raw,
    context="",
    temperature=0.1,
    max_tokens=2048,
    top_p=0.9
):

    client = get_groq_client()

    response = client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[
            {
                "role": "system",
                "content": """
You are an expert Tamil-to-Thanglish transliteration
specialist.

Convert Tamil speech into Thanglish using English
alphabets only.

STRICT RULES:

1. Tamil words must use English letters.
2. English words must remain in English.
3. Never translate Tamil into English.
4. Never output Tamil Unicode script.
5. Preserve the original spoken meaning.
6. Correct spelling naturally.
7. Do not summarize or remove sentences.
8. Preserve Tamil-English mixed speech.
9. Use natural conversational Tamil.
10. Return only the corrected Thanglish.

EXAMPLES:

எனக்கு இன்னைக்கு ஆபீஸ் போகணும்.
Enakku innikku office poganum.

நான் வீட்டுக்கு போயிட்டு வரேன்.
Naan veetukku poittu varen.

நாளைக்கு மீட்டிங் இருக்கு.
Naalaikku meeting irukku.

எனக்கு ஒரு coffee வேண்டும்.
Enakku oru coffee venum.

I am going to office.
I am going to office.

Do not translate Tamil into English.
Do not return Tamil script.
"""
            },
            {
                "role": "user",
                "content": f"""
Context: {context}

Convert this transcript into Thanglish:

{raw}
"""
            }
        ],

        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p
    )

    return response.choices[0].message.content.strip()


# ==========================================
# 3. THANGLISH TO TAMIL-ENGLISH SPEECH SCRIPT
# ==========================================

def thanglish_to_speech_script(
    thanglish,
    temperature=0.1
):

    client = get_groq_client()

    response = client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[
            {
                "role": "system",
                "content": """
Convert Thanglish into Tamil script for
Tamil-English mixed speech generation.

Rules:
1. Convert Tamil words into Tamil script.
2. Keep English words in English.
3. Do not translate or summarize.
4. Preserve the original meaning.
5. Return only the speech-ready text.

Example:
Enakku innikku office poganum.

எனக்கு இன்னைக்கு office போகணும்.
"""
            },
            {
                "role": "user",
                "content": thanglish
            }
        ],

        temperature=temperature,
        max_tokens=2048
    )

    return response.choices[0].message.content.strip()


# ==========================================
# 4. SPLIT LONG TEXT
# ==========================================

def split_text(text, max_chars=2200):

    words = text.split()
    chunks = []
    current = ""

    for word in words:

        test = f"{current} {word}".strip()

        if len(test) > max_chars and current:
            chunks.append(current)
            current = word
        else:
            current = test

    if current:
        chunks.append(current)

    return chunks


# ==========================================
# 5. GENERATE SPEECH AUDIO
# ==========================================

def generate_speech_mp3(
    speech_text,
    speaker="meera",
    pace=1.0
):

    if not SARVAM_API_KEY:
        raise ValueError("SARVAM_API_KEY missing in .env")

    if not speech_text.strip():
        raise ValueError("Speech text is empty")

    url = "https://api.sarvam.ai/text-to-speech"

    headers = {
        "api-subscription-key": SARVAM_API_KEY,
        "Content-Type": "application/json"
    }

    chunks = split_text(speech_text)

    audio_parts = []

    for index, chunk in enumerate(chunks):

        payload = {
            "text": chunk,
            "target_language_code": "ta-IN",
            "model": "bulbul:v3",
            "speaker": speaker,
            "pace": pace,
            "output_audio_codec": "mp3",
            "speech_sample_rate": 24000
        }

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=120
        )

        if response.status_code != 200:
            raise Exception(
                f"Sarvam error in chunk {index + 1}: "
                f"{response.status_code} - {response.text}"
            )

        result = response.json()

        if not result.get("audios"):
            raise Exception("No audio returned by Sarvam")

        audio_bytes = base64.b64decode(
            result["audios"][0]
        )

        audio_parts.append(audio_bytes)

    return b"".join(audio_parts)
