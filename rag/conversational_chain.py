# rag/conversational_chain.py

import os

import vertexai
from vertexai.generative_models import GenerativeModel
from rag.chain import retrieve

vertexai.init(
    project=os.environ.get("GCP_PROJECT"),
    location=os.environ.get("GCP_REGION")
)


class ConversationalRAG:
    """
    Best-practice Conversational RAG:
    - Stateless generation (no chat memory for grounding)
    - Retrieval at every turn
    - Optional lightweight memory for query rewriting or summaries
    """

    def __init__(self):
        self.gemini = GenerativeModel(
            "gemini-2.5-flash-lite",
            system_instruction="""
You are a strict retrieval-based research assistant.

RULES:
- Use ONLY the provided CONTEXT to answer.
- Do NOT use prior knowledge.
- If the answer is not in the CONTEXT, say:
  "I don't have enough information in the provided documents."
- Always end with a 'Sources:' section listing document name and page number.
""",
        )

        # Optional memory (for future extensions)
        self.memory_summary = None
        self.last_question = None

    def _build_prompt(self, question: str, context: str) -> str:
        return f"""
### CONTEXT (authoritative - use ONLY this):
{context}

### QUESTION:
{question}

### INSTRUCTIONS:
- Answer ONLY using the CONTEXT
- Do not use prior knowledge
- If missing, say you don't know

### ANSWER:
"""

    def ask(self, question: str, top_k: int = 4) -> dict:
        # -------------------------
        # 1. OPTIONAL: query enhancement using history
        # -------------------------
        if self.last_question:
            query = f"{self.last_question} {question}"
        else:
            query = question

        self.last_question = question

        # -------------------------
        # 2. RETRIEVAL
        # -------------------------
        chunks = retrieve(query, top_k=top_k)

        context = "\n\n".join(
            f"[{c['source']} p.{c['page']}]\n{c['text']}"
            for c in chunks
        )

        # -------------------------
        # 3. BUILD PROMPT
        # -------------------------
        prompt = self._build_prompt(question, context)

        # -------------------------
        # 4. GENERATION (stateless)
        # -------------------------
        response = self.gemini.generate_content(prompt)

        # -------------------------
        # 5. RETURN
        # -------------------------
        return {
            "answer": response.text,
            "sources": [f"{c['source']} p.{c['page']}" for c in chunks],
        }