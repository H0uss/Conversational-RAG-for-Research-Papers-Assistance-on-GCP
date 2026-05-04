import json
import os

from chunker.extract import extract_pages
from google.cloud import storage


# Read from environment variables
GCS_INPUT  = os.environ.get("GCS_INPUT_BUCKET")
GCS_OUTPUT = os.environ.get("GCS_OUTPUT_BUCKET")
GCP_PROJECT = os.environ.get("GCP_PROJECT")      # optional
GCP_REGION  = os.environ.get("GCP_REGION")       # optional


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if len(chunk) > 50:
            chunks.append(chunk)
        start += chunk_size - chunk_overlap
    return chunks


def build_chunk_records(pages: list[dict]) -> list[dict]:
    records = []
    for page in pages:
        chunks = chunk_text(page["text"])
        for i, chunk in enumerate(chunks):
            records.append({
                "id": f"{page['source']}_p{page['page']}_c{i}",
                "source": page["source"],
                "page": page["page"],
                "chunk_index": i,
                "text": chunk,
            })
    return records


def process_corpus():
    if not GCS_INPUT or not GCS_OUTPUT:
        raise ValueError("GCS_INPUT_BUCKET and GCS_OUTPUT_BUCKET must be set as environment variables")

    client = storage.Client(project=GCP_PROJECT) if GCP_PROJECT else storage.Client()

    bucket_in  = client.bucket(GCS_INPUT)
    bucket_out = client.bucket(GCS_OUTPUT)

    all_chunks = []
    for blob in bucket_in.list_blobs(prefix="corpus/"):
        if not blob.name.endswith(".pdf"):
            continue

        local = f"/tmp/{blob.name.split('/')[-1]}"
        blob.download_to_filename(local)

        pages  = extract_pages(local)
        chunks = build_chunk_records(pages)
        all_chunks.extend(chunks)

        print(f"  {blob.name}: {len(pages)} pages → {len(chunks)} chunks")

    jsonl = "\n".join(json.dumps(c) for c in all_chunks)
    bucket_out.blob("chunks/all_chunks.jsonl").upload_from_string(jsonl)

    print(f"Total: {len(all_chunks)} chunks saved.")


if __name__ == "__main__":
    process_corpus()