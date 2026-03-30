from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List

import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


def load_env() -> None:
    # loads backend/.env if present (works even if uvicorn is run from a different folder)
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path, override=True)


def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages_text: List[str] = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        pages_text.append(txt)
    raw = "\n".join(pages_text)
    # light cleanup (keep it simple)
    raw = raw.replace("\x00", " ")
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def chunk_text_words(text: str, chunk_words: int = 400, overlap_words: int = 60) -> List[str]:
    # chunk by words, because it's easy to explain in viva/video
    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap_words)
    return chunks


def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)


def normalize_embeddings(x: np.ndarray) -> np.ndarray:
    # L2 normalize (so dot product ~= cosine similarity)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return (x / norms).astype(np.float32)


def embed_texts(embedder: SentenceTransformer, texts: List[str]) -> np.ndarray:
    emb = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    if emb.dtype != np.float32:
        emb = emb.astype(np.float32)
    return normalize_embeddings(emb)


def require_gemini_key() -> str:
    # in case server started before you created .env, reload it here too
    load_env()
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY. Put it in backend/.env")
    return key

