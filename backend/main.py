"""FastAPI application entrypoint for AgentMind Cognitive Memory Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import (
    routes_analytics,
    routes_chat,
    routes_cognitive,
    routes_graph,
    routes_memories,
)
from backend.api.deps import get_container
from backend.config import settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize AgentMind container on startup."""
    get_container()
    yield


app = FastAPI(
    title="AgentMind — Agentic Cognitive Memory Engine",
    description="Standalone multi-layer cognitive memory infrastructure with Memory DNA, Hybrid Retrieval, Temporal Knowledge Graph, Reflection Engine, and Explainable AI.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.parsed_cors_origins() + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_chat.router)
app.include_router(routes_memories.router)
app.include_router(routes_graph.router)
app.include_router(routes_cognitive.router)
app.include_router(routes_analytics.router)
