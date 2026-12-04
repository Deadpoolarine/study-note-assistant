"""FastAPI backend.  Run: uvicorn api:app --reload

There is no login, so run it only on your own computer.
Interactive documentation: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

import config
from generator import LLMError, answer_question
from ingest import Embedder, IngestError, delete_document, ingest_pdf, list_documents, open_collection

state: dict = {}
# One database operation that changes data at a time.
write_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Loaded once at start-up, because loading the model is slow.
    settings = config.load_settings()
    state.update(settings=settings, embedder=Embedder(), collection=open_collection(settings))
    yield
    state.clear()


app = FastAPI(title="Study Notes Assistant", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": state["collection"].count(),
            "provider": config.llm_provider(), "model": config.llm_model()}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    name = file.filename or "notes.pdf"
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
    if b"%PDF-" not in data[:1024]:
        raise HTTPException(400, "This does not look like a PDF file.")
    try:
        with write_lock:
            return ingest_pdf(data, name, state["collection"], state["embedder"], state["settings"])
    except IngestError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/ask")
def ask(body: Question):
    if not body.question.strip():
        raise HTTPException(400, "Type a question.")
    try:
        return answer_question(body.question.strip(), state["collection"], state["embedder"], state["settings"])
    except LLMError as error:
        raise HTTPException(502, str(error)) from error


@app.get("/documents")
def documents():
    return list_documents(state["collection"])


@app.delete("/documents/{file_name}")
def remove(file_name: str):
    with write_lock:
        removed = delete_document(state["collection"], file_name)
    if not removed:
        raise HTTPException(404, "No document has that name.")
    return {"removed_chunks": removed}
