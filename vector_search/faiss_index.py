# vector_search/faiss_index.py
import json
import os
import numpy as np
import faiss
import pickle

from google.cloud import storage, bigquery


# Environment variables
GCP_PROJECT = os.environ.get("GCP_PROJECT")
GCS_EMBEDDINGS_BUCKET = os.environ.get("GCS_EMBEDDINGS_BUCKET")


if not GCP_PROJECT or not GCS_EMBEDDINGS_BUCKET:
    raise ValueError(
        "Missing required env vars: GCP_PROJECT, GCS_EMBEDDINGS_BUCKET"
    )


def load_embeddings_from_gcs() -> tuple[np.ndarray, list[dict]]:
    """Load embeddings.json from GCS and return matrix + metadata list."""
    print("Loading embeddings from GCS...")

    client = storage.Client(project=GCP_PROJECT)
    bucket = client.bucket(GCS_EMBEDDINGS_BUCKET)
    blob = bucket.blob("index_data/embeddings.json")

    content = blob.download_as_text()

    vectors = []
    metadata = []

    for line in content.splitlines():
        if not line.strip():
            continue

        rec = json.loads(line)

        vectors.append(rec["embedding"])
        metadata.append({
            "id": rec["id"],
            "source": rec["restricts"][0]["allow"][0],
            "page": rec["restricts"][1]["allow"][0],
        })

    matrix = np.array(vectors, dtype=np.float32)

    print(f"✅ Loaded {len(vectors)} embeddings, shape: {matrix.shape}")
    return matrix, metadata


def build_faiss_index(matrix: np.ndarray) -> faiss.Index:
    print("Building FAISS index...")

    dimensions = matrix.shape[1]

    faiss.normalize_L2(matrix)

    index = faiss.IndexFlatIP(dimensions)
    index.add(matrix)

    print(f"✅ FAISS index built — {index.ntotal} vectors indexed")
    return index


def save_index_locally(index: faiss.Index, metadata: list[dict]):
    faiss.write_index(index, "vector_search/faiss.index")

    with open("vector_search/faiss_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    print("✅ Index saved locally")


def load_index_locally() -> tuple[faiss.Index, list[dict]]:
    index = faiss.read_index("vector_search/faiss.index")

    with open("vector_search/faiss_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)

    print(f"✅ Loaded FAISS index ({index.ntotal} vectors)")
    return index, metadata


def search(query_embedding, index, metadata, top_k: int = 5):
    query = np.array([query_embedding], dtype=np.float32)
    faiss.normalize_L2(query)

    scores, indices = index.search(query, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        results.append({
            "id": metadata[idx]["id"],
            "source": metadata[idx]["source"],
            "page": metadata[idx]["page"],
            "score": float(score),
        })

    return results


def fetch_chunk_texts(chunk_ids: list[str]) -> dict[str, str]:
    """Fetch chunk text from BigQuery by ID → {id: text}."""
    bq = bigquery.Client(project=GCP_PROJECT)

    ids_str = ", ".join(f"'{cid}'" for cid in chunk_ids)

    rows = bq.query(f"""
        SELECT id, text
        FROM `{GCP_PROJECT}.rag_store.chunks`
        WHERE id IN ({ids_str})
    """).result()

    return {row.id: row.text for row in rows}


if __name__ == "__main__":
    matrix, metadata = load_embeddings_from_gcs()
    index = build_faiss_index(matrix)
    save_index_locally(index, metadata)

    print("\n✅ All done — FAISS index ready for querying")