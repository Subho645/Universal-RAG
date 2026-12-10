import json
from rag_pipeline import get_qdrant_client, retrieve

tests = json.load(open("tests.json", encoding="utf-8"))
client = get_qdrant_client
hits = 0
for t in tests:
    res = retrieve(t["q"], client, top_k=5)
    ok = any(t["must_contain"].lower() in r["content"].lower() for r in res)
    hits += ok
    print("PASS" if ok else "FAIL", "-", t["q"])
print(f"{hits}/{len(tests)} questions had the answer in the top 5 chunks")