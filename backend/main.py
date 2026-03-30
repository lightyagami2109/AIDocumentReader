from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List

import google.generativeai as genai
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from rag_store import RAGStore
from utils_rag import (
    chunk_text_words,
    embed_texts,
    extract_text_from_pdf,
    get_embedder,
    load_env,
    require_gemini_key,
)


load_env()

app = FastAPI(title="Student RAG Backend (PDF + FAISS + Gemini)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# global-ish objects (simple demo style)
STORE = RAGStore()
EMBEDDER = None  # lazy loaded (so server starts fast)


def get_embedder_cached():
    global EMBEDDER
    if EMBEDDER is None:
        print("\n[backend] Loading embedding model (first time only)...")
        EMBEDDER = get_embedder()
        print("[backend] Embedding model loaded.\n")
    return EMBEDDER


def _print_debug_for_upload(chunks: List[str], embeddings: np.ndarray) -> None:
    print("\n========== DEBUG: CHUNKS (first 3) ==========")
    for i, c in enumerate(chunks[:3]):
        print(f"\n--- chunk #{i} (words={len(c.split())}) ---")
        print(c[:900] + ("..." if len(c) > 900 else ""))

    print("\n========== DEBUG: EMBEDDINGS (first 2, first 12 dims) ==========")
    if embeddings.shape[0] > 0:
        print("emb[0][:12] =", embeddings[0][:12].tolist())
    if embeddings.shape[0] > 1:
        print("emb[1][:12] =", embeddings[1][:12].tolist())
    print("embedding shape =", tuple(embeddings.shape))


def _print_debug_for_retrieval(results: List[Dict[str, Any]]) -> None:
    print("\n========== DEBUG: RETRIEVED CHUNKS ==========")
    for r in results:
        i = r["chunk_index"]
        score = r["score"]
        text = r["text"]
        print(f"\n--- retrieved chunk #{i} (score={score:.4f}) ---")
        print(text[:900] + ("..." if len(text) > 900 else ""))


def _gemini_answer(question: str, retrieved_chunks: List[str]) -> str:
    api_key = require_gemini_key()
    genai.configure(api_key=api_key)

    context = "\n\n".join([f"[Chunk {i+1}]\n{c}" for i, c in enumerate(retrieved_chunks)])

    prompt = f"""
You are helping with a student RAG assignment on stock market & investment analysis.

IMPORTANT RULES:
- Use ONLY the provided context chunks.
- If the context does not contain the answer, say: "I don't know based on the uploaded PDF."
- Keep the answer simple and student-like. Don't sound like a robot.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER (based only on context):
""".strip()

    model = genai.GenerativeModel("gemini-2.5-flash")
    resp = model.generate_content(prompt)
    return (resp.text or "").strip()


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "has_pdf": STORE.is_ready(), "chunks": len(STORE.chunks or [])}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return {"ok": False, "error": "Please upload a PDF file."}

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = os.path.join(tmpdir, file.filename)
        with open(pdf_path, "wb") as f:
            f.write(await file.read())

        text = extract_text_from_pdf(pdf_path)
        if not text:
            return {"ok": False, "error": "Could not extract text from PDF (maybe scanned image PDF)."}

        chunks = chunk_text_words(text, chunk_words=420, overlap_words=70)
        if not chunks:
            return {"ok": False, "error": "No chunks created from PDF text."}

        embeddings = embed_texts(get_embedder_cached(), chunks)
        STORE.build(embeddings=embeddings, chunks=chunks)

        _print_debug_for_upload(chunks, embeddings)

        return {
            "ok": True,
            "filename": file.filename,
            "num_chunks": len(chunks),
            "embedding_dim": int(embeddings.shape[1]),
        }


@app.post("/ask")
async def ask(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if not STORE.is_ready():
            return {"ok": False, "error": "No PDF uploaded yet. Upload first."}

        question = (payload.get("question") or "").strip()
        top_k = int(payload.get("top_k") or 5)
        top_k = max(3, min(top_k, 8))

        if not question:
            return {"ok": False, "error": "Question is empty."}

        q_emb = embed_texts(get_embedder_cached(), [question])  # (1, dim)
        results_raw = STORE.search(q_emb, top_k=top_k)

        results: List[Dict[str, Any]] = []
        for idx, score, chunk_text in results_raw:
            results.append(
                {
                    "chunk_index": idx,
                    "score": score,
                    "text": chunk_text,
                }
            )

        _print_debug_for_retrieval(results)

        retrieved_texts = [r["text"] for r in results]
        answer = _gemini_answer(question=question, retrieved_chunks=retrieved_texts)

        return {"ok": True, "question": question, "answer": answer, "retrieved": results}
    except Exception as e:
        # so frontend gets a clean JSON error instead of fetch failing
        print("\n[backend] ERROR in /ask:", repr(e), "\n")
        return {"ok": False, "error": str(e)}

