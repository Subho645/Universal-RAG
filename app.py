"""
FastAPI Web Interface for Universal RAG
Run: uvicorn app:app --reload
"""

import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import List
from fastapi import Depends, Header
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_pipeline import UniversalRAG, LOADERS

app = FastAPI(title="Universal RAG API", version="1.0")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD")

def check_admin(x_admin_key: str = Header(None)):
    if ADMIN_PASSWORD and x_admin_key != ADMIN_PASSWORD:
        raise HTTPException(401, detail="Admin password required")

app.mount("/static", StaticFiles(directory="static"), name="static")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG instance
rag = UniversalRAG(
    db_path="./rag_db",
    embedding_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
    llm_model=os.getenv("LLM_MODEL", "llama3.2"),
    chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
    chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
    top_k=int(os.getenv("TOP_K", "4")),
)

UPLOAD_DIR = Path("./uploaded_docs")
UPLOAD_DIR.mkdir(exist_ok=True)


class QueryRequest(BaseModel):
    question: str
    source_file: str | None = None


# ─── Routes ───────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    return open("static/index.html", encoding="utf-8").read()

@app.get("/admin", response_class=HTMLResponse)
def admin_page():
    return open("static/admin.html", encoding="utf-8").read()


@app.post("/upload", dependencies=[Depends(check_admin)])
async def upload_files(files: List[UploadFile] = File(...)):
    import hashlib, uuid
    from rag_pipeline import get_qdrant_client, find_doc_by_hash
    qc = get_qdrant_client()
    saved, doc_ids, unsupported, duplicates = [], {}, [], []
    for file in files:
        name = Path(file.filename).name
        if Path(name).suffix.lower() not in LOADERS:
            unsupported.append(name)
            continue
        data = await file.read()
        existing = find_doc_by_hash(qc, hashlib.sha256(data).hexdigest())
        if existing:
            duplicates.append(f"{name} (same content as {existing.get('source_file')})")
            continue
        doc_id = uuid.uuid4().hex
        folder = UPLOAD_DIR / doc_id
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / name
        dest.write_bytes(data)
        saved.append(str(dest))
        doc_ids[str(dest)] = doc_id
    if not saved:
        if duplicates:
            return {"status": "success", "ingested": [], "skipped": unsupported, "duplicates": duplicates}
        raise HTTPException(400, detail=f"No supported files uploaded. Unsupported: {unsupported}")
    try:
        rag.ingest(saved, doc_ids)
    except Exception as e:
        raise HTTPException(500, detail=f"Ingestion failed: {str(e)}")
    return {"status": "success", "ingested": [Path(p).name for p in saved],
            "skipped": unsupported, "duplicates": duplicates}

@app.post("/query")
def query(req: QueryRequest):
    """Ask a question against the ingested documents."""
    if not req.question.strip():
        raise HTTPException(400, detail="Question cannot be empty.")
    try:
        result = rag.query(req.question, req.source_file)
        return result
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, detail=str(e))


@app.get("/status")
def status():
    """Check Ollama connectivity and DB status."""
    import requests as req
    ollama_ok = False
    try:
        r = req.get("http://localhost:11434/api/tags", timeout=5)
        ollama_ok = r.status_code == 200
        models = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        models = []

    try:
        from rag_pipeline import get_qdrant_client
        qc = get_qdrant_client()
        cols = qc.get_collections().collections
        db_exists = len(cols) > 0
    except Exception as e:
        logger.warning(f"Qdrant status check failed: {e}")
        db_exists = False

    return {
        "ollama_running": ollama_ok,
        "available_models": models,
        "db_exists": db_exists,
        "upload_dir": str(UPLOAD_DIR),
    }


@app.delete("/reset", dependencies=[Depends(check_admin)])
def reset_db():
    from rag_pipeline import get_qdrant_client, get_collection_name
    client = get_qdrant_client()
    for col in client.get_collections().collections:
        if col.name.startswith("doc_") or col.name.startswith("documents"):
            client.delete_collection(col.name)
    for f in UPLOAD_DIR.iterdir():
        f.unlink()
    rag.client = None
    return {"status": "reset complete"}
def _file_counts():
    from collections import Counter
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    from rag_pipeline import get_qdrant_client, COLLECTION
    qc = get_qdrant_client()
    if COLLECTION not in [c.name for c in qc.get_collections().collections]:
        return []
    docs = []
    for h in qc.facet(collection_name=COLLECTION, key="doc_id", limit=500).hits:
        pts = qc.scroll(COLLECTION, scroll_filter=Filter(must=[FieldCondition(
            key="doc_id", match=MatchValue(value=h.value))]),
            limit=1, with_payload=True)[0]
        p = pts[0].payload if pts else {}
        docs.append({"id": h.value, "name": p.get("source_file", h.value),
                     "chunks": h.count, "uploaded_at": p.get("uploaded_at", "")})
    names = Counter(d["name"] for d in docs)
    for d in docs:
        d["label"] = d["name"] if names[d["name"]] == 1 else \
            f'{d["name"]} ({d["uploaded_at"][:10]} {d["id"][:4]})'
    return docs

@app.get("/files")
def files():
    return [{"id": d["id"], "label": d["label"]} for d in _file_counts()]

@app.get("/documents", dependencies=[Depends(check_admin)])
def list_documents():
    return _file_counts()

@app.delete("/documents/{doc_id}", dependencies=[Depends(check_admin)])
def delete_document(doc_id: str):
    from qdrant_client.models import Filter, FieldCondition, MatchValue, FilterSelector
    from rag_pipeline import get_qdrant_client, COLLECTION
    if not re.fullmatch(r"[0-9a-f]{32}", doc_id):
        raise HTTPException(400, detail="Invalid document id")
    get_qdrant_client().delete(collection_name=COLLECTION, points_selector=FilterSelector(
        filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])))
    shutil.rmtree(UPLOAD_DIR / doc_id, ignore_errors=True)
    return {"status": "deleted"}
  