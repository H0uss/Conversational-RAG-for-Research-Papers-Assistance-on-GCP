import os

import vertexai
from vertexai.generative_models import GenerativeModel

vertexai.init(
    project=os.environ.get("GCP_PROJECT"),
    location=os.environ.get("GCP_REGION")
)
model = GenerativeModel("gemini-2.5-flash-lite")

response = model.generate_content(
    "What is RAG in one sentence?"
)
print(response.text)