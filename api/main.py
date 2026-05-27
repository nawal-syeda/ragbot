"""
api/main.py — FastAPI app entry point.

Run with:
    uv run uvicorn api.main:app --reload
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from db.database import create_tables
from api.routers import auth


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create DB tables on startup
    await create_tables()
    yield


app = FastAPI(
    title="Research RAG API",
    description="RAG system for academic papers",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(auth.router)


@app.get("/health")
async def health():
    return {"status": "ok"}