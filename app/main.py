from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import router, get_hr_chain
from app.pools import start_pools, shutdown_pools


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Spawn isolated child processes for Paddle and DeepFace. The parent
    # never imports either engine, which prevents the Windows OpenMP /
    # oneDNN double-init crash.
    start_pools()
    # Warm up the HR RAG chain (embeddings + Chroma + Ollama handle) so the
    # first /hr-chat request doesn't pay the ~120MB model load.
    get_hr_chain()
    try:
        yield
    finally:
        shutdown_pools()


app = FastAPI(
    title="CoreSpace AI",
    description="Face Verification Microservice",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)