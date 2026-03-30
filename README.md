# Full-Stack RAG (Student Project)

Topic: **Stock Market & Investment Analysis**

What I built:
- upload a PDF
- extract text
- split into overlapping chunks (word based)
- create embeddings using `sentence-transformers`
- store/search with FAISS (local vector DB)
- Gemini 2.5 Flash answers using only the retrieved chunks

## Folder structure

```
backend/
frontend/
```

## Run (backend)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `backend/.env`:

```bash
GEMINI_API_KEY="YOUR_KEY"
```

Run server:

```bash
uvicorn main:app --reload --port 8000
```

## Run (frontend)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`

## API endpoints

- `POST /upload` (form-data key `file`: PDF)
- `POST /ask` JSON like:

```json
{ "question": "what is theory of diversification?", "top_k": 5 }
```

## Mandatory test queries

1. how to deal with brokerage houses?
2. what is theory of diversification?
3. how to become intelligent investor?
4. how to do business valuation?
5. what is putting all eggs in one basket analogy?

## Debug logs (for demo video)

Backend prints:
- first 3 chunks (preview)
- 2 embedding vectors (first 12 numbers)
- retrieved chunks before Gemini answers

