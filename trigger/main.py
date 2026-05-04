import os
import functions_framework
from google.cloud import aiplatform


# Environment variables
GCP_PROJECT = os.environ.get("GCP_PROJECT")
GCP_REGION = os.environ.get("GCP_REGION")
PIPELINE_TEMPLATE_PATH = os.environ.get("PIPELINE_TEMPLATE_PATH")
PIPELINE_BUCKET = os.environ.get("GCS_PIPELINE_BUCKET")


@functions_framework.cloud_event
def on_new_pdf(cloud_event):
    data = cloud_event.data

    bucket = data["bucket"]
    name = data["name"]

    if not name.endswith(".pdf") or not name.startswith("corpus/"):
        return  # ignore irrelevant files

    gcs_pdf_uri = f"gs://{bucket}/{name}"
    print(f"New PDF detected: {gcs_pdf_uri}")

    if not GCP_PROJECT or not GCP_REGION or not PIPELINE_TEMPLATE_PATH:
        raise ValueError(
            "Missing required env vars: GCP_PROJECT, GCP_REGION, PIPELINE_TEMPLATE_PATH"
        )

    # Init Vertex AI
    aiplatform.init(
        project=GCP_PROJECT,
        location=GCP_REGION
    )

    job = aiplatform.PipelineJob(
        display_name=f"ingest-{name.split('/')[-1].replace('.pdf', '')}",
        template_path=PIPELINE_TEMPLATE_PATH,
        parameter_values={
            "gcs_pdf_uri": gcs_pdf_uri
        },
    )

    job.submit()
    print(f" Pipeline triggered: {job.resource_name}")