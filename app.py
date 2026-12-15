"""
app.py — Web UI for the Cognitive Routing & RAG engines
--------------------------------------------------------
Ask one question, get one best answer, computed by running every engine in
this repo (Phase 1 router → Phase 2 content engine → Phase 3 combat engine →
synthesis) and fusing their outputs.

Run:
    uvicorn app:app --reload --port 8000
    # or simply: python app.py
Then open http://127.0.0.1:8000
"""

import os
from pathlib import Path
from typing import Dict, List, Literal

# MUST be set before torch / faiss are imported (engine_bus imports them
# lazily, so here is early enough). faiss and torch each ship their own
# OpenMP runtime; when the embedding model is used from a worker thread — as
# it is on every request — the competing thread pools segfault the process on
# macOS. Pinning OpenMP to one thread is the documented workaround and costs
# nothing at this model size. setdefault, so a deliberate env value wins.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

import engine_bus  # noqa: E402  (after load_dotenv so the key is visible)

VERSION = "2.2"
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Cognitive Routing & RAG — Multi-Engine Answer Bus",
              version="1.0.0")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    threshold: float = Field(engine_bus.DEFAULT_THRESHOLD, ge=-1.0, le=1.0)
    mode: Literal["auto", "direct", "panel"] = "auto"
    history: List[Dict[str, str]] = Field(default_factory=list, max_length=20)


# Warm-up runs in the BACKGROUND, not blocking startup: on a first run the
# embedding model is downloaded from HuggingFace (~90 MB), which took ~2
# minutes on a clean machine. Blocking startup on that made the server look
# dead — the page wouldn't load at all. Now the page serves immediately and
# the UI shows a "warming up" state until the index is ready.
WARM_STATE = {"state": "cold", "reason": []}


@app.on_event("startup")
async def _warm() -> None:
    import asyncio

    async def _run():
        WARM_STATE["state"] = "warming"
        print("[startup] warming the router… (first run downloads the "
              "embedding model, ~90 MB — this can take a minute or two)")
        result = await asyncio.get_event_loop().run_in_executor(None, engine_bus.warmup)
        if result.get("warmed"):
            WARM_STATE["state"] = "warm"
            print("[startup] router warm — FAISS index ready.")
        else:
            WARM_STATE["state"] = "unavailable"
            WARM_STATE["reason"] = result.get("reason", [])
            print(f"[startup] router NOT warm: {'; '.join(WARM_STATE['reason'])}")

    asyncio.ensure_future(_run())   # fire and forget — startup returns now


@app.middleware("http")
async def _no_cache(request, call_next):
    resp = await call_next(request)
    if not request.url.path.startswith("/api"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/health")
def health():
    caps = engine_bus.capabilities()
    return {"ok": True, "capabilities": caps,
            "warm": WARM_STATE["state"], "version": VERSION,
            "model": os.getenv("GROQ_MODEL", "llama3-8b-8192")}


@app.get("/api/personas")
def personas():
    from phase1_router import BOT_PERSONAS
    return {"personas": [{"bot_id": k, **v} for k, v in BOT_PERSONAS.items()]}


@app.post("/api/ask")
async def ask(req: AskRequest):
    try:
        return await engine_bus.answer_query(req.query, req.threshold, req.mode, req.history)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:  # noqa: BLE001
        return JSONResponse(status_code=500,
                            content={"detail": f"{e.__class__.__name__}: {e}"})


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1",
                port=int(os.getenv("PORT", "8000")), reload=False)
