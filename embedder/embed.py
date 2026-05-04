# embedder/embed.py
import json
import time
import os

from google.cloud import aiplatform, storage
from vertexai.language_models import TextEmbeddingModel


# Environment variables
GCP_PROJECT = os.environ.get("GCP_PROJECT")
GCP_REGION = os.environ.get("GCP_REGION")

GCS_CHUNKS_BUCKET = os.environ.get("GCS_CHUNKS_BUCKET")
GCS_EMBEDDINGS_BUCKET = os.environ.get("GCS_EMBEDDINGS_BUCKET")


def embed_chunks(
    batch_size: int = 15,
) -> str:
    """Embed all chunks and save as JSONL for Vector Search indexing."""

    if not all([GCP_PROJECT, GCP_REGION, GCS_CHUNKS_BUCKET, GCS_EMBEDDINGS_BUCKET]):
        raise ValueError(
            "Missing required environment variables: "
            "GCP_PROJECT, GCP_REGION, GCS_CHUNKS_BUCKET, GCS_EMBEDDINGS_BUCKET"
        )

    # Init Vertex AI
    aiplatform.init(project=GCP_PROJECT, location=GCP_REGION)
    model = TextEmbeddingModel.from_pretrained("text-embedding-004")

    # Load chunks from GCS
    client = storage.Client(project=GCP_PROJECT)

    bucket = client.bucket(GCS_CHUNKS_BUCKET)
    blob = bucket.blob("chunks/all_chunks.jsonl")
    chunks = [json.loads(l) for l in blob.download_as_text().splitlines()]

    # Embed in batches
    embeddings_jsonl = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c["text"] for c in batch]

        embeddings = model.get_embeddings(texts)

        for chunk, emb in zip(batch, embeddings):
            embeddings_jsonl.append(json.dumps({
                "id": chunk["id"],
                "embedding": emb.values,
                "restricts": [
                    {"namespace": "source", "allow": [chunk["source"]]},
                    {"namespace": "page", "allow": [str(chunk["page"])]},
                ],
                "crowding_tag": chunk["source"],
            }))

        print(f"Embedded {min(i + batch_size, len(chunks))}/{len(chunks)}")
        time.sleep(0.5)

    # Save to GCS
    out_bucket = client.bucket(GCS_EMBEDDINGS_BUCKET)
    out_blob_path = "index_data/embeddings.json"

    out_bucket.blob(out_blob_path).upload_from_string(
        "\n".join(embeddings_jsonl)
    )

    return f"gs://{GCS_EMBEDDINGS_BUCKET}/{out_blob_path}"


if __name__ == "__main__":
    embed_chunks()