import os, re, math
from typing import List, Dict
from pypdf import PdfReader

def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def read_pdf(path: str) -> str:
    reader = PdfReader(path)
    text = []
    for page in reader.pages:
        t = page.extract_text() or ""
        text.append(t)
    return "\n".join(text)

def load_documents(data_dir: str) -> List[Dict]:
    docs = []
    for root, _, files in os.walk(data_dir):
        for fn in files:
            p = os.path.join(root, fn)
            if fn.lower().endswith((".txt", ".md")):
                content = read_txt(p)
            elif fn.lower().endswith(".pdf"):
                content = read_pdf(p)
            else:
                continue
            docs.append({"path": p, "text": content})
    return docs

def clean_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s

def chunk_text(text: str, chunk_size=700, overlap=120) -> List[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end])
        chunks.append(clean_text(chunk))
        if end == len(words): break
        start = max(0, end - overlap)
    return chunks
