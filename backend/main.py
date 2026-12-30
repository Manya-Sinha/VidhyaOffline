import asyncio
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from .db import init_db
from .ollama_client import close_ollama_client, warm_ollama
from .rag import warmup_rag
from .routes.documents import router as documents_router
from .routes.ai import router as ai_router
from .routes.state import router as state_router
from .routes.materials import router as materials_router
from .routes.progress import router as progress_router
from .routes.speech import router as speech_router
from .routes.srs import router as srs_router
from .study_tools import router as study_router

init_db()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm embedding model + LanceDB in threadpool and Ollama keep_alive in background.
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, warmup_rag)
    warmup_task = asyncio.create_task(warm_ollama())
    try:
        yield
    finally:
        warmup_task.cancel()
        await close_ollama_client()


app = FastAPI(lifespan=lifespan)

# CORS for local dev (frontend runs on http://localhost:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents_router)
app.include_router(ai_router)
app.include_router(state_router)
app.include_router(materials_router)
app.include_router(speech_router)
app.include_router(progress_router)
app.include_router(srs_router)
app.include_router(study_router)

@app.get("/health")
async def health_check():
    return {"status": "ok"}

# Serve the built frontend when it exists; Vite serves it during development.
static_dir = Path(__file__).parent.parent / "static"
if static_dir.is_dir():
    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_frontend(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404)
        frontend_root = static_dir.resolve()
        requested_path = (static_dir / full_path).resolve()
        try:
            requested_path.relative_to(frontend_root)
        except ValueError:
            raise HTTPException(status_code=404)
        if requested_path.is_file():
            return FileResponse(requested_path)
        return FileResponse(frontend_root / "index.html")
