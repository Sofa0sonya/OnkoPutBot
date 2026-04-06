from fastapi import FastAPI
from pydantic import BaseModel

from app.rag_system import MedicalRAGSystem

app = FastAPI()

rag = MedicalRAGSystem()  

class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_question(req: QuestionRequest):
    answer = rag.process_question(req.question)
    return {"answer": answer}