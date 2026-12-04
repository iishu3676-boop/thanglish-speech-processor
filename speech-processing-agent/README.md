# Speech-Processing Agent

CrewAI workflow for Groq Whisper transcription, Thanglish cleanup, and optional FAISS RAG context.

## Requirements
- Python 3.12
- UV
- Groq API key

## Windows setup
```powershell
python --version
py --list
pip install uv
uv python install 3.12
uv init --python 3.12
uv venv --python 3.12
.venv\Scripts\activate
uv pip install -r requirements.txt
copy .env.example .env
```
Edit `.env` and add your Groq API key. Then run:
```powershell
uv run streamlit run app.py
```

## Workflow
MP3 -> Groq Whisper Large V3 Turbo -> conservative Thanglish cleanup -> CrewAI processor/reviewer/evaluator.
Optional PDF/TXT documents are indexed with HuggingFace embeddings and FAISS; retrieved context is used during cleanup and review.

## Notes
- First run may download embedding model weights.
- Whisper API file-size limits apply; split larger audio before uploading.
- Check model availability and API parameters in Groq console if the selected model is unavailable.
- Use `.env.example` as the template and do not commit `.env`.
