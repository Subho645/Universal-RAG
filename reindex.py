import os, uuid
from pathlib import Path
from rag_pipeline import UniversalRAG, LOADERS

rag = UniversalRAG(chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
                   chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")))
paths, doc_ids = [], {}
for p in Path("uploaded_docs").rglob("*"):
    if p.is_file() and p.suffix.lower() in LOADERS:
        paths.append(str(p))
        parent = p.parent.name
        doc_ids[str(p)] = parent if len(parent) == 32 else uuid.uuid4().hex
rag.ingest(paths, doc_ids)
print("done:", len(paths), "files")