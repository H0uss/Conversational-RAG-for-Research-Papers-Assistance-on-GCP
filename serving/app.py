# serving/app.py
import logging, json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag.chain import answer          # our RAG chain from Phase 4
from rag.conversational_chain import ConversationalRAG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-server")

app = FastAPI(title="Paper RAG Assistant", version="1.0")

# One conversational session per server instance
# In production use session IDs + external storage
_conv_rag = ConversationalRAG()

class QueryRequest(BaseModel):
    question: str
    top_k:    int  = 5
    mode:     str  = "single"  # "single" or "conversational"

class QueryResponse(BaseModel):
    answer:  str
    sources: list
    mode:    str

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=QueryResponse)
async def predict(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    if len(req.question) > 1000:
        raise HTTPException(400, "Question too long (max 1000 chars)")

    logger.info(json.dumps({
        "event": "predict", "mode": req.mode,
        "question": req.question[:100]
    }))

    if req.mode == "conversational":
        result = _conv_rag.ask(req.question, top_k=req.top_k)
    else:
        result = answer(req.question, top_k=req.top_k)

    return QueryResponse(answer=result["answer"],
                         sources=result["sources"], mode=req.mode)