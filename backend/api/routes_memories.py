"""Memory Vault CRUD, DNA inspection, hybrid search, and lifecycle endpoints."""

from __future__ import annotations

from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException

from backend.api.deps import AgentMindContainer, get_container, resolve_authorized_user
from backend.engine.extractor import compute_confidence_score, compute_importance_score, extract_keywords
from backend.engine.security import mask_sensitive_data, sanitize_text
from backend.schemas.memory import (
    MemoryCreateRequest,
    MemoryDNA,
    MemorySearchRequest,
    MemoryStatus,
    MemoryType,
    MemoryUpdateRequest,
    StorageTier,
    utc_now,
)

router = APIRouter(prefix="/api/memories", tags=["memories"])


@router.get("")
def list_memories(
    user_id: str = "default_user",
    memory_type: MemoryType | None = None,
    storage_tier: StorageTier | None = None,
    include_inactive: bool = False,
    q: str | None = None,
    limit: int = 200,
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    records = container.lifecycle.list_memories(
        user_id=effective_user,
        include_inactive=include_inactive,
        memory_type=memory_type,
        storage_tier=storage_tier,
        limit=limit,
    )
    if q:
        ql = q.lower()
        records = [
            r
            for r in records
            if ql in r.content.lower()
            or ql in r.category.lower()
            or any(ql in e.lower() for e in r.related_entities)
        ]
    # Strip large embedding vector from list view while keeping metadata complete
    items = [r.model_dump(mode="json", exclude={"embedding"}) for r in records]
    return {"user_id": effective_user, "count": len(items), "items": items}


@router.post("")
def create_memory(
    payload: MemoryCreateRequest,
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if payload.user_id == "default_user" and auth_user != "default_user" else payload.user_id
    sanitized, _ = sanitize_text(payload.content)
    masked, redacted = mask_sensitive_data(sanitized)
    entities = [e["name"] for e in container.ner.extract(masked)]
    expires_at = utc_now() + timedelta(hours=payload.expires_in_hours) if payload.expires_in_hours else None

    importance = (
        payload.importance_score
        if payload.importance_score is not None
        else compute_importance_score(masked, payload.memory_type, pinned=payload.pinned)
    )
    confidence = (
        payload.confidence_score
        if payload.confidence_score is not None
        else compute_confidence_score("explicit_user")
    )

    candidate = MemoryDNA(
        user_id=effective_user,
        session_id=payload.session_id,
        content=masked,
        memory_type=payload.memory_type,
        category=payload.category,
        storage_tier=payload.storage_tier,
        retention_policy=payload.retention_policy,
        access_scope=payload.access_scope,
        importance_score=importance,
        confidence_score=confidence,
        freshness_score=1.0,
        source_references=payload.source_references or ["manual_api"],
        expires_at=expires_at,
        pinned=payload.pinned,
        related_entities=entities,
        keywords=extract_keywords(masked),
        embedding=container.embedder.embed(masked),
        embedding_model_version=container.embedder.model_version,
        access_permissions=payload.access_permissions,
        origin_kind="explicit_user",
        metadata={"sensitive_redacted": redacted},
    )
    mutation = container.lifecycle.ingest_candidate(candidate)
    container.twin.get_or_build(effective_user)
    stored = container.lifecycle.get_memory(effective_user, mutation.memory_id or candidate.memory_id)
    return {
        "mutation": mutation.model_dump(mode="json"),
        "memory": stored.model_dump(mode="json", exclude={"embedding"}) if stored else None,
    }


@router.post("/search")
def search_memories(
    payload: MemorySearchRequest,
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if payload.user_id == "default_user" and auth_user != "default_user" else payload.user_id
    items, graph_facts, ep_summaries, tokens_used = container.retriever.retrieve(
        user_id=effective_user,
        session_id=payload.session_id,
        query=payload.query,
        top_k=payload.top_k,
        token_budget=payload.token_budget,
        memory_types=[m.value for m in payload.memory_types] if payload.memory_types else None,
        storage_tiers=[t.value for t in payload.storage_tiers] if payload.storage_tiers else None,
        include_archived=payload.include_archived,
        include_historical=payload.include_historical,
        time_start=payload.time_start,
        time_end=payload.time_end,
        requester_roles=payload.requester_roles,
        episodes=container.episodic.list_episodes(effective_user, limit=30),
    )
    if items:
        container.lifecycle.reinforce_memories(effective_user, [it.memory_id for it in items])
    return {
        "query": payload.query,
        "count": len(items),
        "tokens_used": tokens_used,
        "items": [it.model_dump(mode="json") for it in items],
        "graph_facts": graph_facts,
        "episode_summaries": ep_summaries,
    }


@router.post("/maintenance")
def run_lifecycle_maintenance(
    user_id: str = "default_user",
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    res = container.lifecycle.run_maintenance(user_id)
    return {"user_id": user_id, **res}


@router.get("/{memory_id}")
def get_memory_dna(
    memory_id: str,
    user_id: str = "default_user",
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    rec = container.lifecycle.get_memory(user_id, memory_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Memory not found")
    data = rec.model_dump(mode="json")
    data["embedding_preview"] = data["embedding"][:8]
    data["embedding_dim"] = len(data["embedding"])
    data.pop("embedding", None)
    return data


@router.patch("/{memory_id}")
def update_memory_dna(
    memory_id: str,
    payload: MemoryUpdateRequest,
    user_id: str = "default_user",
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    updates = payload.model_dump(exclude_none=True)
    if "status" in updates and isinstance(updates["status"], MemoryStatus):
        updates["status"] = updates["status"].value
    if "memory_type" in updates:
        updates["memory_type"] = updates["memory_type"].value
    if "storage_tier" in updates:
        updates["storage_tier"] = updates["storage_tier"].value
    if "retention_policy" in updates:
        updates["retention_policy"] = updates["retention_policy"].value
    updated = container.lifecycle.update_memory(user_id, memory_id, updates)
    if not updated:
        raise HTTPException(status_code=404, detail="Memory not found")
    container.twin.get_or_build(user_id)
    return updated.model_dump(mode="json", exclude={"embedding"})


@router.delete("/{memory_id}")
def delete_memory(
    memory_id: str,
    user_id: str = "default_user",
    hard_delete: bool = True,
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    rec = container.lifecycle.get_memory(user_id, memory_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Memory not found")
    result = container.lifecycle.delete_memory(user_id, memory_id, hard_delete=hard_delete)
    container.twin.get_or_build(user_id)
    return {"deleted": memory_id, **result}
