"""
app.py — web UI for the Cognitive Routing RAG project
------------------------------------------------------
Run:  uvicorn app:app --port 8000      then open http://127.0.0.1:8000

Endpoints
  GET  /              the interactive page (ui/index.html)
  GET  /api/health    is the embedding model loaded? is the LLM configured?
  GET  /api/knowledge the passages the similarity search runs over
  GET  /api/personas  the three bot personas
  POST /api/ask       run one prompt through the whole pipeline (see pipeline.py)
"""

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

# PyTorch (via sentence-transformers) and FAISS each ship their own OpenMP runtime; on macOS
# (Intel especially) loading both inside a server process can crash it with no traceback.
# These must be set before either library is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from typing import List, Literal

from dotenv import load_dotenv

load_dotenv()  # must run before pipeline reads GROQ_API_KEY / GROQ_MODEL

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import pipeline  # noqa: E402
from phase1_router import BOT_PERSONAS  # noqa: E402

UI_FILE = Path(__file__).parent / "ui" / "index.html"
_state = {"ready": False, "error": None, "started": False}
_start_lock = threading.Lock()


def _warm():
    try:
        pipeline.warm_up()
        _state["ready"] = True
    except Exception as e:  # noqa: BLE001
        _state["error"] = f"{type(e).__name__}: {e}"


def _ensure_warming():
    """Start loading the embedding model once, in the background, so the page opens at once.
    Called at startup AND from /api/health: on serverless hosts the startup hook may not run
    before the first request, and the UI waits for embeddings_ready before enabling Ask."""
    with _start_lock:
        if not _state["started"]:
            _state["started"] = True
            threading.Thread(target=_warm, daemon=True).start()


@asynccontextmanager
async def _lifespan(_app):
    _ensure_warming()
    yield


app = FastAPI(title="Cognitive Routing RAG", lifespan=_lifespan)


class Turn(BaseModel):
    role: Literal["user", "bot"]
    text: str = Field(max_length=4000)


class AskRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    bot: str = "auto"
    threshold: float = Field(0.30, ge=0.0, le=1.0)
    top_k: int = Field(4, ge=1, le=10)
    min_context_score: float = Field(0.20, ge=0.0, le=1.0)
    history: List[Turn] = []
    web: bool = True


@app.get("/")
def index():
    return FileResponse(UI_FILE)


@app.get("/api/health")
def health():
    _ensure_warming()
    if not _state["ready"] and not _state["error"]:
        # Serverless hosts (Vercel) freeze background threads once a response is sent, so the
        # warm-up thread may never finish there. Load in this request instead: single-flight and
        # ~1 s with ONNX; on a normal server the startup thread has usually finished already.
        _warm()
    return {"embeddings_ready": _state["ready"], "embeddings_error": _state["error"],
            "llm_configured": pipeline.llm_configured(), "llm_provider": pipeline.llm_provider(), "llm_providers": pipeline.llm_providers(),
            "llm_model": pipeline.llm_model_name(), "llm_fallbacks": pipeline.llm_models()[1:],
            "knowledge_passages": len(pipeline.KNOWLEDGE_BASE), "web_search": pipeline.web_enabled(),
            "vector_index": __import__("vindex").backend_name()}


@app.get("/api/knowledge")
def knowledge():
    return {"passages": pipeline.KNOWLEDGE_BASE}


@app.get("/api/personas")
def personas():
    return {"personas": [{"bot_id": k, **v} for k, v in BOT_PERSONAS.items()]}


@app.post("/api/ask")
async def ask(req: AskRequest):
    try:
        return await run_in_threadpool(
            pipeline.run_pipeline, req.prompt, [t.model_dump() for t in req.history], req.bot,
            req.threshold, req.top_k, req.min_context_score, req.web)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/ask/stream")
async def ask_stream(req: AskRequest):
    """Server-Sent Events: "trace" (safety, routing, retrieval) at once, then "token" pieces of the
    answer as the LLM writes them, then "done". The page shows the pipeline before the answer starts."""
    events = pipeline.stream_pipeline(req.prompt, [t.model_dump() for t in req.history], req.bot,
                                      req.threshold, req.top_k, req.min_context_score, req.web)
    try:
        first = await run_in_threadpool(next, events)   # runs stages 1-3; raises on an empty prompt
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    def sse():
        yield f"event: {first['type']}\ndata: {json.dumps(first)}\n\n"
        for ev in events:
            yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
