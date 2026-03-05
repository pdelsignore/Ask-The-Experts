"""
FastAPI application for Ask The Experts.
"""

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import STATIC_DIR
from app import rag

app = FastAPI(title="Ask The Experts")


class AskRequest(BaseModel):
    question: str


@app.post("/api/ask")
async def ask_experts(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    try:
        return rag.ask(req.question.strip())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/experts")
async def list_experts():
    try:
        return {"experts": rag.get_experts()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest")
async def run_ingest():
    from app.ingest import ingest
    try:
        ingest()
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index3.html"))


@app.get("/v1")
async def index_v1():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/v2")
async def index_v2():
    return FileResponse(str(STATIC_DIR / "index2.html"))
