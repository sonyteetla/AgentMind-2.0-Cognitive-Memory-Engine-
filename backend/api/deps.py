"""Dependency container and authentication/user-isolation helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import Header, HTTPException, status

from backend.config import Settings, settings
from backend.engine.digital_twin import DigitalTwinManager
from backend.engine.episodic import EpisodicManager
from backend.engine.extractor import MemoryExtractor
from backend.engine.health import MemoryHealthMonitor
from backend.engine.lifecycle import MemoryLifecycleManager
from backend.engine.orchestrator import AgenticWorkflowOrchestrator
from backend.engine.query_resolver import QueryResolver
from backend.engine.reflection import ReflectionEngine
from backend.engine.retriever import HybridRetriever
from backend.engine.security import AuditLogger
from backend.engine.temporal_kg import TemporalKnowledgeGraph
from backend.ml.classifier import IntentClassifier
from backend.ml.embeddings import EmbeddingEngine
from backend.ml.llm_provider import create_llm_provider
from backend.ml.ner import EntityExtractor
from backend.storage.document_store import create_document_store
from backend.storage.graph_store import TemporalGraphStore
from backend.storage.vector_store import VectorStore


class AgentMindContainer:
    """Wires all storage, ML, cognitive, and observability components cleanly."""

    def __init__(self, cfg: Settings) -> None:
        self.settings = cfg
        Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)
        self.doc_store = create_document_store(
            storage_mode=cfg.storage_mode,
            mongodb_uri=cfg.mongodb_uri,
            mongodb_db=cfg.mongodb_db,
            data_dir=cfg.data_dir,
        )
        self.vector_store = VectorStore(cfg.data_dir, dim=cfg.embedding_dim)
        self.graph_store = TemporalGraphStore(self.doc_store)

        self.embedder = EmbeddingEngine(
            backend=cfg.embedding_backend,
            model_name=cfg.embedding_model,
            dim=cfg.embedding_dim,
        )
        # Re-embed persisted records on backend/model change, so vector spaces never mix.
        for row in self.doc_store.find_many("memories"):
            if row.get("status") == "deleted":
                continue
            if row.get("embedding_model_version") != self.embedder.model_version:
                vector = self.embedder.embed(row["content"])
                self.doc_store.update_one("memories", {"user_id": row["user_id"], "memory_id": row["memory_id"]},
                    {"$set": {"embedding": vector, "embedding_model_version": self.embedder.model_version}})
                if row.get("status") == "active":
                    self.vector_store.upsert(row["memory_id"], row["user_id"], vector)
        self.ner = EntityExtractor(spacy_model=cfg.spacy_model)
        self.classifier = IntentClassifier(self.embedder)
        self.llm = create_llm_provider(
            provider=cfg.llm_provider,
            model=cfg.llm_model,
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            timeout_seconds=cfg.llm_timeout_seconds,
        )

        self.audit = AuditLogger(self.doc_store)
        self.kg = TemporalKnowledgeGraph(self.graph_store, self.ner)
        self.lifecycle = MemoryLifecycleManager(
            doc_store=self.doc_store,
            vector_store=self.vector_store,
            embedder=self.embedder,
            kg=self.kg,
            audit=self.audit,
        )
        self.extractor = MemoryExtractor(self.embedder, self.ner)
        self.resolver = QueryResolver(self.classifier, self.ner)
        self.retriever = HybridRetriever(
            lifecycle=self.lifecycle,
            vector_store=self.vector_store,
            embedder=self.embedder,
            ner=self.ner,
            kg=self.kg,
        )
        self.episodic = EpisodicManager(self.doc_store)
        self.reflection = ReflectionEngine(self.doc_store, self.lifecycle, self.embedder)
        self.twin = DigitalTwinManager(self.doc_store, self.lifecycle, self.kg)
        self.health = MemoryHealthMonitor(self.doc_store, self.lifecycle, self.kg)
        self.orchestrator = AgenticWorkflowOrchestrator(
            doc_store=self.doc_store,
            resolver=self.resolver,
            extractor=self.extractor,
            retriever=self.retriever,
            lifecycle=self.lifecycle,
            episodic=self.episodic,
            reflection=self.reflection,
            twin=self.twin,
            llm=self.llm,
            audit=self.audit,
        )


@lru_cache(maxsize=1)
def get_container() -> AgentMindContainer:
    """Singleton AgentMind engine container."""
    return AgentMindContainer(settings)


def resolve_authorized_user(
    requested_user_id: str | None = None,
    x_user_id: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> str:
    """Validate optional API key and return effective user_id for isolation."""
    valid_keys = settings.parsed_api_keys()
    provided_key = x_api_key
    if not provided_key and authorization and authorization.lower().startswith("bearer "):
        provided_key = authorization[7:].strip()

    if settings.require_auth or valid_keys:
        if not provided_key or provided_key not in valid_keys:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
            )

    return (x_user_id or requested_user_id or "default_user").strip() or "default_user"
