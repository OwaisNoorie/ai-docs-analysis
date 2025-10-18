import os, pickle
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from utils import load_documents, chunk_text
import numpy as np

app = FastAPI(title="Docs Assistant")

# Serve the tiny web UI
app.mount("/",
          StaticFiles(directory="web", html=True),
          name="web")

# Lazy globals
MODEL = None
KNN = None
META = None
X = None

def load_index():
    global MODEL, KNN, META, X
    if MODEL is None:
        MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    with open("index/embeddings.pkl","rb") as f:
        data = pickle.load(f)
        X = data["X"]; META = data["meta"]
    with open("index/knn.pkl","rb") as f:
        KNN = pickle.load(f)

class AskRequest(BaseModel):
    query: str
    k: int = 5

@app.post("/ask")
def ask(req: AskRequest):
    load_index()
    q_emb = MODEL.encode([req.query], normalize_embeddings=True)
    dist, idx = KNN.kneighbors(q_emb, n_neighbors=min(req.k, len(META)))
    idx = idx[0]; dist = dist[0]
    results = []
    for i, d in zip(idx, dist):
        m = META[int(i)]
        results.append({
            "source": m["source"],
            "score": float(1 - d),
            "snippet": m["text"][:600] + ("..." if len(m["text"])>600 else "")
        })
    answer = synthesize_answer(req.query, results)
    return {"answer": answer, "citations": results}

def synthesize_answer(query, hits):
    # Simple extractive synthesis: pick 2–3 best snippets and stitch
    top = hits[:3]
    bullets = []
    for h in top:
        bullets.append(f"- {h['snippet']}")
    return (
        f"Here’s what I found for: “{query}”\n\n"
        + "\n".join(bullets)
        + "\n\n(See sources below.)"
    )

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    path = os.path.join("data", file.filename)
    with open(path, "wb") as f:
        f.write(await file.read())
    return {"ok": True, "path": path, "msg": "File uploaded. Run the indexer again to include it."}
