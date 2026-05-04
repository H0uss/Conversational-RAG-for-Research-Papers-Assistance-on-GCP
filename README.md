# Research Paper Q&A Assistant

An AI assistant that helps researchers, students, and engineers
**understand complex research papers** through natural language Q&A.

The system retrieves the most relevant passages from your paper corpus
and grounds Gemini's answers in the actual text — with exact citations
(paper name + page number). No hallucination, no guessing.
Built end-to-end on Google Cloud Platform.

## Flow Overview

Research Papers (PDFs in GCS)  
↓  
PyPDF2 text extraction  
↓  
Cleaning (headers, footers, references noise)  
↓  
Chunking — 512 tokens, 64-token overlap  
(preserves paper sections and context)  
↓  
Vertex AI text-embedding-004  
task_type=RETRIEVAL_DOCUMENT → 768-dim vectors  
↓  
FAISS index (IndexFlatIP, semantic similarity)  
BigQuery (chunk text + paper metadata lookup)  
↓  
User question  
task_type=RETRIEVAL_QUERY → query embedding  
↓  
Top-5 most relevant passages retrieved  
↓  
Gemini 2.5 Flash Lite  
"Answer using ONLY the provided context.  
Cite paper name and page number."  
↓  
Grounded answer + citations


## Stack

| Layer | Technology |
|---|---|
| PDF extraction | PyPDF2 |
| Embeddings | Vertex AI text-embedding-004 |
| Vector search | FAISS (IndexFlatIP, cosine similarity) |
| Chunk + metadata store | BigQuery |
| LLM | Gemini-2.5-flash-lite (Vertex AI Model Garden) |
| Serving | FastAPI + Cloud Run |
| Pipeline orchestration | Vertex AI Pipelines (KFP) |
| Auto-ingestion trigger | Eventarc + Cloud Functions |
| Storage | Cloud Storage |