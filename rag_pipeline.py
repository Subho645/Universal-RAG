"""
Universal RAG Pipeline
- Supports: PDF, DOCX, TXT, CSV, XLSX, JSON, HTML, MD
- Auto-detects document structure
- Uses Ollama for embeddings and LLM (no API keys needed)
- Qdrant as vector store (cloud or local)
"""

import os
import re
import json
import uuid
import logging
from pathlib import Path
from typing import List, Dict, Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
from dotenv import load_dotenv
import os

load_dotenv()
# ─────────────────────────────────────────────
# QDRANT CONFIG — set via environment variables
# ─────────────────────────────────────────────
QDRANT_HOST    = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT    = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION = "documents_v2"
EMBED_DIM      = 768  # nomic-embed-text output dimension


# ─────────────────────────────────────────────
# 1. DOCUMENT LOADERS
# ─────────────────────────────────────────────

def load_txt(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"content": text, "metadata": {"source": path, "type": "txt"}}]


def load_pdf(path: str) -> List[Dict]:
    try:
        import pdfplumber
        docs = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                tables = page.extract_tables()
                for table in tables:
                    rows = [" | ".join(str(c) for c in row if c) for row in table if any(row)]
                    text += "\n" + "\n".join(rows)
                if text.strip():
                    docs.append({
                        "content": text.strip(),
                        "metadata": {"source": path, "type": "pdf", "page": i + 1}
                    })
        return docs
    except ImportError:
        logger.error("pdfplumber not installed. Run: pip install pdfplumber")
        return []


def load_docx(path: str) -> List[Dict]:
    try:
        from docx import Document
        doc = Document(path)
        chunks = []
        current = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                if current:
                    chunks.append("\n".join(current))
                    current = []
            else:
                current.append(text)
        if current:
            chunks.append("\n".join(current))
        return [
            {"content": c, "metadata": {"source": path, "type": "docx", "chunk": i}}
            for i, c in enumerate(chunks) if c.strip()
        ]
    except ImportError:
        logger.error("python-docx not installed. Run: pip install python-docx")
        return []


def load_csv(path: str) -> List[Dict]:
    import csv
    docs = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            content = " | ".join(f"{k}: {v}" for k, v in row.items() if v and v.strip())
            if content.strip():
                docs.append({
                    "content": content,
                    "metadata": {"source": path, "type": "csv", "row": i + 1}
                })
    return docs


def load_xlsx(path: str) -> List[Dict]:
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True)
        docs = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
            for i, row in enumerate(rows[1:], 1):
                content = " | ".join(
                    f"{headers[j]}: {v}" for j, v in enumerate(row) if v is not None
                )
                if content.strip():
                    docs.append({
                        "content": content,
                        "metadata": {"source": path, "type": "xlsx", "sheet": sheet_name, "row": i}
                    })
        return docs
    except ImportError:
        logger.error("openpyxl not installed. Run: pip install openpyxl")
        return []


def load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    def flatten(obj, prefix=""):
        if isinstance(obj, dict):
            return " | ".join(f"{prefix}{k}: {flatten(v, '')}" for k, v in obj.items())
        elif isinstance(obj, list):
            return "; ".join(flatten(item) for item in obj if item)
        else:
            return str(obj)

    docs = []
    if isinstance(data, list):
        for i, item in enumerate(data):
            content = flatten(item)
            docs.append({"content": content, "metadata": {"source": path, "type": "json", "index": i}})
    else:
        content = flatten(data)
        docs.append({"content": content, "metadata": {"source": path, "type": "json"}})
    return docs


def load_html(path: str) -> List[Dict]:
    try:
        from bs4 import BeautifulSoup
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        return [{"content": text, "metadata": {"source": path, "type": "html"}}]
    except ImportError:
        logger.error("beautifulsoup4 not installed. Run: pip install beautifulsoup4")
        return []


def load_markdown(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"content": text, "metadata": {"source": path, "type": "markdown"}}]


LOADERS = {
    ".txt":      load_txt,
    ".pdf":      load_pdf,
    ".docx":     load_docx,
    ".doc":      load_docx,
    ".csv":      load_csv,
    ".xlsx":     load_xlsx,
    ".xls":      load_xlsx,
    ".json":     load_json,
    ".html":     load_html,
    ".htm":      load_html,
    ".md":       load_markdown,
    ".markdown": load_markdown,
}


def load_document(path: str) -> List[Dict]:
    ext = Path(path).suffix.lower()
    loader = LOADERS.get(ext)
    if not loader:
        logger.warning(f"Unsupported file type: {ext} — skipping {path}")
        return []
    logger.info(f"Loading {path} ...")
    return loader(path)


# ─────────────────────────────────────────────
# 2. SMART CHUNKER
# ─────────────────────────────────────────────

def detect_record_pattern(text: str):
    from collections import Counter
    candidates = re.findall(r'\b([A-Z][a-zA-Z]*(?:\s[A-Z][a-zA-Z]*){0,2})\s+is\b', text)
    if not candidates:
        return None
    counts = Counter(candidates)
    most_common_phrase, freq = counts.most_common(1)[0]
    if freq >= 3:
        return most_common_phrase
    return None


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    separators = ["\n\n", "\n", ". ", ", ", " ", ""]
    for sep in separators:
        if sep and sep in text:
            parts = text.split(sep)
            chunks = []
            current = ""
            for part in parts:
                candidate = current + sep + part if current else part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current.strip())
                    current = part
            if current:
                chunks.append(current.strip())
            if overlap > 0 and len(chunks) > 1:
                overlapped = [chunks[0]]
                for i in range(1, len(chunks)):
                    tail = chunks[i - 1][-overlap:]
                    overlapped.append(tail + " " + chunks[i])
                return [c for c in overlapped if c.strip()]
            return [c for c in chunks if c.strip()]
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]


def smart_chunk(doc: Dict, chunk_size: int = 300, overlap: int = 50) -> List[Dict]:
    content = doc["content"]
    meta = doc["metadata"]
    file_type = meta.get("type", "txt")

    if file_type in ("csv", "xlsx"):
        return [doc]

    if file_type == "json" and "index" in meta:
        return [doc]

    if file_type == "txt":
        pattern = detect_record_pattern(content)
        if pattern:
            logger.info(f"Detected record pattern: '{pattern}' — splitting on delimiter")
            raw_chunks = re.split(rf'(?=\b{re.escape(pattern)}\b)', content)
            chunks = [c.strip() for c in raw_chunks if c.strip()]
            if len(chunks) > 1:
                return [
                    {"content": c, "metadata": {**meta, "chunk": i}}
                    for i, c in enumerate(chunks)
                ]

    text_chunks = chunk_text(content, chunk_size, overlap)
    merged = []
    i = 0
    while i < len(text_chunks):
        current = text_chunks[i]
        if len(current) < 100 and i + 1 < len(text_chunks):
            current = current + "\n" + text_chunks[i + 1]
            i += 2
        else:
            i += 1
        merged.append(current)

    return [
        {"content": c, "metadata": {**meta, "chunk": j}}
        for j, c in enumerate(merged)
    ]


# ─────────────────────────────────────────────
# 3. OLLAMA EMBEDDING
# ─────────────────────────────────────────────

def get_ollama_embedding(text: str, model: str = "nomic-embed-text") -> List[float]:
    import requests
    text = text[:4000] if len(text) > 4000 else text
    resp = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": model, "prompt": text},
        timeout=60
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


# ─────────────────────────────────────────────
# 4. VECTOR STORE (Qdrant)
# ─────────────────────────────────────────────

def get_qdrant_client():
    from qdrant_client import QdrantClient
    # If host contains http:// or https://, use url param instead
    if QDRANT_HOST.startswith("http://") or QDRANT_HOST.startswith("https://"):
        url = f"{QDRANT_HOST}:{QDRANT_PORT}"
        client = QdrantClient(
            url=url,
            api_key=QDRANT_API_KEY,
            timeout=60,
        )
    else:
        client = QdrantClient(
            host=QDRANT_HOST,
            port=QDRANT_PORT,
            api_key=QDRANT_API_KEY,
            timeout=60,
        )
    return client




_sparse_model = None
_reranker = None

def get_sparse_model():
    global _sparse_model
    if _sparse_model is None:
        from fastembed import SparseTextEmbedding
        _sparse_model = SparseTextEmbedding("Qdrant/bm25")
    return _sparse_model

def sparse_docs(texts):
    from qdrant_client.models import SparseVector
    return [SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in get_sparse_model().embed(texts)]

def sparse_query(text):
    from qdrant_client.models import SparseVector
    e = list(get_sparse_model().query_embed(text))[0]
    return SparseVector(indices=e.indices.tolist(), values=e.values.tolist())

def rerank(query, results, keep):
    """Re-read each candidate against the question and reorder. Skips quietly if it fails."""
    global _reranker
    if len(results) <= 1:
        return results
    try:
        import math
        if _reranker is None:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)
        scores = _reranker.predict([(query, r["content"]) for r in results])
        ranked = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)
        out = []
        for s, r in ranked[:keep]:
            r = dict(r)
            r["distance"] = 1 - 1 / (1 + math.exp(-float(s)))
            out.append(r)
        return out
    except Exception as e:
        logger.warning(f"Reranker skipped: {e}")
        return results[:keep]
def ensure_collection(client):
    from qdrant_client.models import (Distance, VectorParams, SparseVectorParams, Modifier,
        PayloadSchemaType, TextIndexParams, TextIndexType, TokenizerType)
    if COLLECTION not in [c.name for c in client.get_collections().collections]:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config={"dense": VectorParams(size=EMBED_DIM, distance=Distance.COSINE)},
            sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
        )
        logger.info(f"Created collection '{COLLECTION}'")
    for field in ("source_file", "doc_id", "file_hash"):
        try:
            client.create_payload_index(COLLECTION, field, PayloadSchemaType.KEYWORD)
        except Exception:
            pass
    try:
        client.create_payload_index(COLLECTION, "text", TextIndexParams(
            type=TextIndexType.TEXT, tokenizer=TokenizerType.WORD,
            min_token_len=2, max_token_len=30, lowercase=True))
    except Exception:
        pass

def find_doc_by_hash(client, file_hash):
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    if COLLECTION not in [c.name for c in client.get_collections().collections]:
        return None
    pts = client.scroll(COLLECTION, scroll_filter=Filter(must=[FieldCondition(
        key="file_hash", match=MatchValue(value=file_hash))]),
        limit=1, with_payload=True)[0]
    return pts[0].payload if pts else None

def ingest_documents(
    file_paths: List[str],
    db_path: str = "./rag_db",       # kept for API compatibility, unused with Qdrant
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    embedding_model: str = "nomic-embed-text",
    doc_ids: Dict[str, str] = None
):
    from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue, FilterSelector

    client = get_qdrant_client()

    for path in file_paths:
        raw_docs = load_document(path)
        if not raw_docs:
            continue

        all_chunks = []
        for doc in raw_docs:
            chunks = smart_chunk(doc, chunk_size, chunk_overlap)
            all_chunks.extend(chunks)

        if not all_chunks:
            continue

        ensure_collection(client)
        import hashlib
        from datetime import datetime
        doc_id = (doc_ids or {}).get(path) or uuid.uuid4().hex
        file_hash = hashlib.sha256(open(path, "rb").read()).hexdigest()
        uploaded_at = datetime.now().isoformat(timespec="seconds")

        logger.info(f"Indexing {len(all_chunks)} chunks for {Path(path).name} → '{COLLECTION}'")

        batch_size = 50
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i + batch_size]
            points = []
            sparse = sparse_docs([c["content"] for c in batch])
            for chunk, sp in zip(batch, sparse):
                embedding = get_ollama_embedding(chunk["content"], embedding_model)
                # Qdrant payload must have only string/int/float/bool values
                payload = {
                    "text":        chunk["content"],
                    "source":      str(chunk["metadata"].get("source", path)),
                    "source_file": Path(path).name,
                    "doc_type":    str(chunk["metadata"].get("type", "")),
                    "chunk_index": int(chunk["metadata"].get("chunk", 0)),
                    "doc_id":      doc_id,
                    "file_hash":   file_hash,
                    "uploaded_at": uploaded_at,
                }
                points.append(PointStruct(
                    id=str(uuid.uuid4()),
                    vector={"dense": embedding, "bm25": sp},
                    payload=payload,
                ))
            client.upsert(collection_name=COLLECTION, points=points)
            logger.info(f"  Upserted batch {i}–{i + len(batch)}")

        logger.info(f"Done indexing: {Path(path).name}")

    logger.info("All documents ingested.")
    return client


# ─────────────────────────────────────────────
# 5. RETRIEVAL
# ─────────────────────────────────────────────
def diversify(results, top_k, per_doc):
    """Pick the best chunks, but at most `per_doc` from any single document."""
    picked, counts, rest = [], {}, []
    for r in results:                      # results are already sorted best-first
        d = r["metadata"].get("doc_id", "")
        if counts.get(d, 0) < per_doc:
            picked.append(r)
            counts[d] = counts.get(d, 0) + 1
        else:
            rest.append(r)
        if len(picked) == top_k:
            break
    for r in rest:                         # backfill if other docs had too few matches
        if len(picked) >= top_k:
            break
        picked.append(r)
    picked.sort(key=lambda x: x["distance"])
    return picked
def retrieve(query: str, client, top_k: int = 8, source_file: str = None) -> List[Dict]:
    from qdrant_client.models import (Filter, FieldCondition, MatchText, MatchValue,
                                      Prefetch, FusionQuery, Fusion)

    if COLLECTION not in [c.name for c in client.get_collections().collections]:
        return []

    query_embedding = get_ollama_embedding(query)
    logger.info(f"Query: '{query}' (file: {source_file or 'all'})")

    def flt(fname=None, text=None):
        must = []
        if fname:
            must.append(FieldCondition(key="doc_id", match=MatchValue(value=fname)))
        if text:
            must.append(FieldCondition(key="text", match=MatchText(text=text)))
        return Filter(must=must) if must else None

    def item(payload, distance):
        return {"content": payload["text"],
                "metadata": {"source": payload.get("source", ""),
                             "doc_id": payload.get("doc_id", "")},
                "distance": distance}

    

    # ── person-name lookup ──
    name_results = []
    name_match = re.search(
        r'(?:OF|ABOUT|FOR)\s+([A-Z]+(?:\s[A-Z]+){0,2})(?:\?|$|\s+IS|\s+HAS|\s+WAS)',
        query.upper())
    if name_match:
        matched = name_match.group(1).strip()
        non_name_words = {"POLICE", "THE", "ORDER", "GOVERNMENT", "DISTRICT", "STATE",
                          "DEPARTMENT", "INDIA", "BENGAL", "WEST", "RULES", "ACT",
                          "SECTION", "ARTICLE", "CLAUSE", "LIST", "AWARD", "STATION"}
        if (len(matched.split()) > 3 or len(matched) > 40
                or set(matched.split()).issubset(non_name_words)):
            name_match = None
    if name_match:
        full_name = name_match.group(1).strip()
        logger.info(f"Extracted name: {full_name}")
        for term in [full_name] + [w for w in full_name.split() if len(w) > 2]:
            pts = client.scroll(collection_name=COLLECTION,
                                scroll_filter=flt(source_file, term), limit=10,
                                with_payload=True, with_vectors=False)[0]
            name_results = [item(p.payload, 0.0) for p in pts]
            if name_results:
                break

      # ── name found: send only that record ──
    if name_results:
        final = name_results[:top_k]
        for i, d in enumerate(final):
            logger.info(f"  Chunk {i}: {d['content'][:80]}")
        return final

    # ── hybrid search: dense + BM25, fused with RRF inside Qdrant ──
    doc_filter = flt(source_file)
    hits = client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(query=get_ollama_embedding(query), using="dense", limit=30, filter=doc_filter),
            Prefetch(query=sparse_query(query), using="bm25", limit=30, filter=doc_filter),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=20,
        with_payload=True,
    ).points
    candidates = [item(p.payload, rank / 100) for rank, p in enumerate(hits)]

    # ── rerank, then cap chunks per document ──
    candidates = rerank(query, candidates, keep=12)
    if source_file:
        final = candidates[:top_k]
    else:
        final = diversify(candidates, top_k, max(2, top_k // 2))

    logger.info(f"Candidates: {len(hits)}, sending {len(final)}")
    for i, d in enumerate(final):
        logger.info(f"  Chunk {i}: {d['content'][:80]}")
    return final  

# ─────────────────────────────────────────────
# 6. OLLAMA LLM ANSWER GENERATION
# ─────────────────────────────────────────────

def generate_answer(query: str, context_docs: List[Dict], model: str = "llama3.2") -> str:
    import requests

    if not context_docs:
        return "I could not find relevant information in the documents."

    context = "\n\n---\n\n".join(
        f"[Source: {d['metadata'].get('source', 'unknown')}]\n{d['content']}"
        for d in context_docs
    )

    prompt = f"""You are a precise information extraction assistant.
The user has asked a specific question. The answer IS present in the context below.
Extract and state it directly and concisely.
Do NOT say the information is missing. Do NOT summarize all records.
Just answer the specific question asked.

Context:
{context}

Question: {query}

Answer (be specific and direct):"""

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_predict": 300, "num_ctx": 4096},
        },
        timeout=600,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()
     

# ─────────────────────────────────────────────
# 7. MAIN PIPELINE CLASS
# ─────────────────────────────────────────────

class UniversalRAG:
    def __init__(
        self,
        db_path: str = "./rag_db",          # unused with Qdrant, kept for compatibility
        embedding_model: str = "nomic-embed-text",
        llm_model: str = "llama3.2",
        chunk_size: int = 300,
        chunk_overlap: int = 50,
        top_k: int = 8,
    ):
        self.db_path         = db_path
        self.embedding_model = embedding_model
        self.llm_model       = llm_model
        self.chunk_size      = chunk_size
        self.chunk_overlap   = chunk_overlap
        self.top_k           = top_k
        self.client          = None

    def _get_client(self):
        if not self.client:
            self.client = get_qdrant_client()
        return self.client

    def ingest(self, paths: List[str],doc_ids: Dict[str, str] = None):
        file_paths = []
        for p in paths:
            path = Path(p)
            if path.is_dir():
                for f in path.rglob("*"):
                    if f.suffix.lower() in LOADERS:
                        file_paths.append(str(f))
            elif path.is_file():
                file_paths.append(str(path))
            else:
                logger.warning(f"Path not found: {p}")

        self.client = ingest_documents(
            file_paths,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            embedding_model=self.embedding_model,
            doc_ids=doc_ids,
        )

    def load(self):
        self.client = get_qdrant_client()

    def query(self, question: str, source_file: str = None ) -> Dict[str, Any]:
        client = self._get_client()
        context_docs = retrieve(question, client, self.top_k, source_file)
        answer = generate_answer(question, context_docs, self.llm_model)
        return {
            "question": question,
            "answer":   answer,
            "sources":  [
                {"source": d["metadata"].get("source", ""), "score": round(1 - d["distance"], 3)}
                for d in context_docs
            ]
        }

    def interactive(self):
        print("\n=== Universal RAG — Interactive Mode ===")
        print("Type 'exit' to quit.\n")
        self.load()
        while True:
            question = input("You: ").strip()
            if question.lower() in ("exit", "quit", "q"):
                print("Goodbye!")
                break
            if not question:
                continue
            result = self.query(question)
            print(f"\nAnswer: {result['answer']}")
            print("Sources:", ", ".join(s["source"] for s in result["sources"]))
            print()