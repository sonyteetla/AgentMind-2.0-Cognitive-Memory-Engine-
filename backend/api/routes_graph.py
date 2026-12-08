"""Temporal Knowledge Graph inspection and query endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from backend.api.deps import AgentMindContainer, get_container, resolve_authorized_user

router = APIRouter(prefix="/api/graph", tags=["knowledge-graph"])


@router.get("")
def get_knowledge_graph(
    user_id: str = "default_user",
    include_historical: bool = True,
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    graph = container.kg.get_full_graph(effective_user, include_historical=include_historical)
    return graph.model_dump(mode="json")


@router.get("/temporal")
def query_temporal_facts(
    user_id: str = "default_user",
    predicate: str | None = None,
    include_historical: bool = True,
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    rels = container.kg._store.list_relations(user_id, include_historical=include_historical)
    if predicate:
        rels = [r for r in rels if r.predicate.lower() == predicate.lower()]
    return {
        "user_id": user_id,
        "count": len(rels),
        "relations": [r.model_dump(mode="json") for r in rels],
    }


@router.post("/contradictions/{contradiction_id}/resolve")
def resolve_contradiction(
    contradiction_id: str,
    user_id: str = "default_user",
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    ok = container.kg._store.resolve_contradiction_record(user_id, contradiction_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Contradiction not found")
    return {"resolved": contradiction_id}
