# trigger/main.py
import os

import functions_framework, json, base64
from google.cloud import aiplatform

@functions_framework.cloud_event
def on_new_pdf(cloud_event):
    data   = cloud_event.data
    bucket = data["bucket"]
    name   = data["name"]

    if not name.endswith(".pdf") or not name.startswith("corpus/"):
        return  # ignore non-PDF or non-corpus uploads

    gcs_pdf_uri = f"gs://{bucket}/{name}"
    print(f"New PDF detected: {gcs_pdf_uri}")

    aiplatform.init(
    project=os.environ.get("GCP_PROJECT"),
    location=os.environ.get("GCP_REGION")
                )

    job = aiplatform.PipelineJob(
        display_name=f"ingest-{name.split('/')[-1].replace('.pdf','')}",
        template_path="gs://rag-12-495007-pipeline-staging-rog/ingestion_pipeline.yaml",
        parameter_values={"gcs_pdf_uri": gcs_pdf_uri},
    )
    job.submit()
    print(f"✅ Pipeline triggered: {job.resource_name}")