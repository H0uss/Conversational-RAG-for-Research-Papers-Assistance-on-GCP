# Run this in a Python shell or add to a test_retrieval.py file
import os

import vertexai
from vertexai.language_models import TextEmbeddingModel
from vector_search.faiss_index import fetch_chunk_texts, load_index_locally, search

vertexai.init(
    project=os.environ.get("GCP_PROJECT"),
    location=os.environ.get("GCP_REGION")
)
embed_model = TextEmbeddingModel.from_pretrained("text-embedding-004")

# Load the saved index (from disk, fast)
index, metadata = load_index_locally()

# Ask a question
question = "What is BSACS-FL ?"

# Embed the question
query_emb = embed_model.get_embeddings(
    [question] # important: different from RETRIEVAL_DOCUMENT
)[0].values

# Search
results = search(query_emb, index, metadata, top_k=5)
texts = fetch_chunk_texts([r["id"] for r in results])

print(f"\nTop 5 results for: '{question}'\n")
for i, r in enumerate(results):
    print(f"  {i+1}. {r['source']} — page {r['page']}  (score: {r['score']:.4f})")
    print(f"     {texts.get(r['id'],'')[:120]}...")
