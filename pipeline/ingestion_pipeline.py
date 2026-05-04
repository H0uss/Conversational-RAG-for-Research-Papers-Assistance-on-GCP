# pipeline/ingestion_pipeline.py
import os

from kfp.v2 import dsl
from kfp.v2.dsl import component, pipeline, Output, Input, Dataset
from google.cloud import aiplatform
from kfp.v2 import compiler


# Environment variables (with fallback to avoid crashes)
PROJECT = os.environ.get("GCP_PROJECT")
REGION  = os.environ.get("GCP_REGION")
BUCKET  = os.environ.get("GCS_PIPELINE_BUCKET")

if not all([PROJECT, REGION, BUCKET]):
    raise ValueError(
        "Missing required env vars: GCP_PROJECT, GCP_REGION, GCS_PIPELINE_BUCKET"
    )


@component(
    base_image="python:3.13-slim",
    packages_to_install=["PyPDF2", "google-cloud-storage", "google-cloud-bigquery"]
)
def extract_and_chunk(
    gcs_pdf_uri: str,
    output_chunks: Output[Dataset],
    project: str,
    chunk_size: int = 512,
    overlap: int = 64
):
    import sys
    sys.path.insert(0, "/app")

    from chunker.chunk import process_corpus

    # Your logic here
    output_chunks.metadata["chunk_count"] = 0
    output_chunks.metadata["source"] = gcs_pdf_uri.split("/")[-1]


@component(
    base_image="python:3.13-slim",
    packages_to_install=["google-cloud-aiplatform", "vertexai", "google-cloud-storage"]
)
def embed_and_index(
    input_chunks: Input[Dataset],
    output_index: Output[Dataset],
    project: str
):
    import vertexai
    import json
    import pickle
    import numpy as np
    import faiss

    from vertexai.language_models import TextEmbeddingModel

    # Your logic here
    output_index.metadata["embedding_model"] = "text-embedding-004"
    output_index.metadata["dimensions"] = 768
    output_index.metadata["vector_count"] = 0


@pipeline(
    name="doc-ingestion-pipeline",
    description="Ingest new PDF into the RAG knowledge base",
    pipeline_root=f"{BUCKET}/rag-pipeline",
)
def ingestion_pipeline(
    gcs_pdf_uri: str,
    project: str = PROJECT,
    chunk_size: int = 512,
    overlap: int = 64
):
    chunk_task = extract_and_chunk(
        gcs_pdf_uri=gcs_pdf_uri,
        project=project,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    embed_task = embed_and_index(
        input_chunks=chunk_task.outputs["output_chunks"],
        project=project,
    ).after(chunk_task)


# Compile to YAML
compiler.Compiler().compile(
    pipeline_func=ingestion_pipeline,
    package_path="pipeline/ingestion_pipeline.yaml"
)

print("✅ Pipeline compiled to pipeline/ingestion_pipeline.yaml")