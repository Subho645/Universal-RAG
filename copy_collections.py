from rag_pipeline import get_qdrant_client, ensure_collection, COLLECTION
from qdrant_client.models import PointStruct

c = get_qdrant_client()
ensure_collection(c)
for col in c.get_collections().collections:
    if not col.name.startswith("doc_"):
        continue
    offset = None
    while True:
        pts, offset = c.scroll(col.name, limit=200, with_payload=True,
                               with_vectors=True, offset=offset)
        if pts:
            c.upsert(COLLECTION, points=[PointStruct(id=p.id, vector=p.vector,
                                                     payload=p.payload) for p in pts])
        if offset is None:
            break
    print("copied", col.name)