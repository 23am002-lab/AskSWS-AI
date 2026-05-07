from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_pipeline import ask_question

# Create FastAPI app
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request body format
class ChatRequest(BaseModel):
    question: str

# Root route
@app.get("/")
def root():

    return {
        "message": "AskSWS AI Backend Running"
    }

# Chat route
@app.post("/chat")
def chat(req: ChatRequest):
    try:
        result = ask_question(req.question)

        return {
            "answer": result["answer"],
            "sources": result["sources"]
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc