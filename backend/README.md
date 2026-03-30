# Backend (FastAPI)

This is the backend for my RAG assignment.

What it does:
- upload PDF
- extract text
- chunk it (with overlap)
- make embeddings (sentence-transformers)
- store in FAISS (local)
- retrieve top chunks for a question
- Gemini 2.5 Flash answers using ONLY retrieved context

## Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Gemini API key

Create a `.env` file inside `backend/`:

```bash
GEMINI_API_KEY="YOUR_KEY_HERE"
```

## Run

```bash
uvicorn main:app --reload --port 8000
```

Backend will be at `http://localhost:8000`.

