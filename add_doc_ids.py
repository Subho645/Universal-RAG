import uuid
from rag_pipeline import get_qdrant_client, ensure_collection, COLLECTION
from qdrant_client.models import Filter, FieldCondition, MatchValue

c = get_qdrant_client()
ensure_collection(c)
for h in c.facet(COLLECTION, key="source_file", limit=500).hits:
    c.set_payload(COLLECTION,
        payload={"doc_id": uuid.uuid4().hex, "uploaded_at": "", "file_hash": ""},
        points=Filter(must=[FieldCondition(key="source_file", match=MatchValue(value=h.value))]))
    print("tagged", h.value)