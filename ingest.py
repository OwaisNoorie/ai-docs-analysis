import os, pickle
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
from utils import load_documents, chunk_text

DATA_DIR = "data"
INDEX_DIR = "index"
os.makedirs(INDEX_DIR, exist_ok=True)

def build_index():
    print("Loading documents...")
    docs = load_documents(DATA_DIR)
    all_chunks, meta = [], []
    for d in tqdm(docs, desc="Chunking"):
        chunks = chunk_text(d["text"])
        for ch in chunks:
            all_chunks.append(ch)
            meta.append({"source": d["path"], "text": ch})

    print(f"Total chunks: {len(all_chunks)}")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print("Encoding embeddings...")
    X = model.encode(all_chunks, batch_size=64, show_progress_bar=True, normalize_embeddings=True)

    print("Fitting nearest neighbors...")
    knn = NearestNeighbors(n_neighbors=8, metric="cosine")
    knn.fit(X)

    with open(os.path.join(INDEX_DIR, "embeddings.pkl"), "wb") as f:
        pickle.dump({"X": X, "meta": meta}, f)
    with open(os.path.join(INDEX_DIR, "knn.pkl"), "wb") as f:
        pickle.dump(knn, f)
    print("Index built.")

if __name__ == "__main__":
    build_index()
