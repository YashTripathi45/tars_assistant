import json
import os
import urllib.request
from pathlib import Path
import chromadb
import ollama

from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
NOTES_DIR = BASE_DIR / "notes"
DB_DIR = BASE_DIR / "rag_db"
EMBED_MODEL = "nomic-embed-text"
COLLECTION_NAME = "tars_notes"
SUPPORTED_EXTS = {".md", ".txt", ".c", ".cpp", ".h", ".hpp", ".pdf"}


def unload_model(model_name: str) -> None:
    payload = json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5):
            pass
    except Exception:
        pass


def chunk_text(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    chunks = []
    start = 0
    step = max(1, size - overlap)
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks

def read_note_text(file_path: Path) -> str:
    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return file_path.read_text(encoding="utf-8", errors="ignore")

def get_collection() -> chromadb.Collection:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def ingest_notes(unload_after: bool = True) -> int:
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        p for p in NOTES_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]
    if not files:
        return 0

    col = get_collection()
    # Rebuild cleanly so deleted/edited notes don't leave stale chunks
    existing = col.get()
    if existing and existing.get("ids"):
        col.delete(ids=existing["ids"])

    ids, docs, metadatas, embeddings = [], [], [], []
    for file_path in files:
        raw = read_note_text(file_path)
        for idx, chunk in enumerate(chunk_text(raw)):
            resp = ollama.embed(model=EMBED_MODEL, input=chunk)
            vec = resp["embeddings"][0]
            rel = str(file_path.relative_to(NOTES_DIR))
            ids.append(f"{rel}::{idx}")
            docs.append(chunk)
            metadatas.append({"source": rel, "chunk": idx})
            embeddings.append(vec)

    if ids:
        col.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)

    if unload_after:
        unload_model(EMBED_MODEL)
    return len(ids)


def retrieve_context(query: str, top_k: int = 4, unload_after: bool = True) -> list[dict]:
    col = get_collection()
    if col.count() == 0:
        return []
    resp = ollama.embed(model=EMBED_MODEL, input=query)
    q_vec = resp["embeddings"][0]
    results = col.query(query_embeddings=[q_vec], n_results=top_k)

    if unload_after:
        unload_model(EMBED_MODEL)

    hits = []
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    for doc, meta in zip(docs, metas):
        hits.append({"source": meta.get("source", "note"), "text": doc})
    return hits