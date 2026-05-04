# rag/chain.py
import json, vertexai
import os
from vertexai.language_models import TextEmbeddingModel
from vertexai.generative_models import GenerativeModel
from vector_search.faiss_index import load_index_locally, search, fetch_chunk_texts

vertexai.init(
    project=os.environ.get("GCP_PROJECT"),
    location=os.environ.get("GCP_REGION")
)


_embed_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
_gemini = GenerativeModel("gemini-2.5-flash-lite")
_index, _metadata = load_index_locally()   


def retrieve(question: str, top_k: int = 5) -> list[dict]:
    """Embed question → FAISS search → fetch text from BigQuery."""
    q_emb   = _embed_model.get_embeddings(
        [question])[0].values
    results = search(q_emb, _index, _metadata, top_k=top_k)
    texts   = fetch_chunk_texts([r["id"] for r in results])
    for r in results:
        r["text"] = texts.get(r["id"], "")
    return results

def answer(question: str, top_k: int = 5) -> dict:
    """Full RAG: retrieve → augment prompt → generate answer."""
    chunks = retrieve(question, top_k=top_k)

    # Build grounded context block with citations
    context = "\n\n".join([
        f"[Source: {c['source']}, page {c['page']}]\n{c['text']}"
        for c in chunks
    ])

    # System prompt — instructs Gemini to stay grounded
    prompt = f"""You are an expert research assistant helping users
understand academic papers.

Answer the question using ONLY the context provided below.
- Explain technical concepts in clear, accessible language
- If equations or methods are mentioned, describe what they mean intuitively
- If the answer is not in the context, say: "This is not covered in the provided papers."
- Always cite the paper name and page number at the end of your answer

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

    response = _gemini.generate_content(
        prompt,
        generation_config={
            "temperature":      0.7,   
            "max_output_tokens": 1024,
        },
    )

    return {
        "answer":  response.text,
        "sources": [
            {"source": c["source"], "page": c["page"], "score": round(c["score"],4)}
            for c in chunks
        ],
    }

if __name__ == "__main__":
    _embed_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
    _gemini = GenerativeModel("gemini-2.5-flash-lite")
    _index, _metadata = load_index_locally()  

    question = "What is BSACS-FL ?"
    print(answer(question))

