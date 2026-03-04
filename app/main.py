from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import uvicorn
import logging

from app.models import (
    IngestTextRequest,
    SummarizeRequest,
    SummarizeResponse,
    QARequest,
    QAResponse,
    QuizRequest,
    QuizResponse,
)
from app.services.ingest_service import ingest_document
from app.services.summarize_service import summarize_docs
from app.services.qa_service import answer_question
from app.services.quiz_service import generate_quiz
from app.db import get_connection, init_db

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

app = FastAPI(title="Smart Study Assistant API")

# Initialize DB on startup
@app.on_event("startup")
def startup_event():
    init_db()
    logging.info("Database initialized.")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# INGEST TEXT
# ----------------------------
@app.post("/api/ingest/text")
async def api_ingest_text(req: IngestTextRequest):
    doc_id, chunks_indexed = await ingest_document(
        req.title, req.text, req.tags
    )
    return {"doc_id": doc_id, "chunks_indexed": chunks_indexed}


# ----------------------------
# INGEST FILE
# ----------------------------
@app.post("/api/ingest/file")
async def api_ingest_file(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
):
    content = await file.read()

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File exceeds 10MB limit")

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail="File must be UTF-8 encoded text (.txt or .md supported)",
        )

    parsed_tags = [t.strip() for t in tags.split(",")] if tags else []
    doc_title = title or file.filename

    doc_id, chunks_indexed = await ingest_document(
        doc_title, text, parsed_tags
    )

    return {"doc_id": doc_id, "chunks_indexed": chunks_indexed}


# ----------------------------
# SUMMARIZE
# ----------------------------
@app.post("/api/summarize", response_model=SummarizeResponse)
async def api_summarize(req: SummarizeRequest):
    return await summarize_docs(req)


# ----------------------------
# QA
# ----------------------------
@app.post("/api/qa", response_model=QAResponse)
async def api_qa(req: QARequest):
    return await answer_question(req)


# ----------------------------
# QUIZ
# ----------------------------
@app.post("/api/quiz", response_model=QuizResponse)
async def api_quiz(req: QuizRequest):
    return await generate_quiz(req)


# ----------------------------
# LIST DOCUMENTS
# ----------------------------
@app.get("/api/docs")
def api_get_docs():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents ORDER BY created_at DESC")
    docs = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return {"documents": docs}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)