from fastapi import FastAPI, Request
from pydantic import BaseModel
from modules.agents import CoordinatorAgent
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional

app = FastAPI()
context = open("context.txt").read()
coordinator = CoordinatorAgent()
coordinator.setup_knowledge_base(context, persistent_location="./qdrant_data")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For dev only; restrict in prod!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None

@app.post("/ask")
def ask_question(request: QueryRequest):
    result = coordinator.process(request.query, session_id=request.session_id)
    return {
        "answer": result["final_answer"],
        "validation": result.get("validation", ""),
        "relevant_context": result.get("relevant_context", []),
        "session_id": request.session_id or ""
    }
