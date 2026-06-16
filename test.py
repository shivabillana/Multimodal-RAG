from qdrant_client import QdrantClient

qc = QdrantClient(path="./qdrant_data")
COLLECTION = "annual_reports"

# total points — should equal the number of pages you ingested (one point per page)
count = qc.count(collection_name=COLLECTION, exact=True).count
print(f"Total points (pages) in '{COLLECTION}': {count}")

# peek at a few points to confirm vectors + metadata
points, _ = qc.scroll(collection_name=COLLECTION, limit=3, with_payload=True, with_vectors=True)
print("\nSample points:")
for p in points:
    dim = len(p.vector) if p.vector else 0
    print(f"  id={p.id}  vector_dim={dim}")
    print(f"     payload={p.payload}")

qc.close()