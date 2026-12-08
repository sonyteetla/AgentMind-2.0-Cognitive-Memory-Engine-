"""MCP server exposing authenticated AgentMind cognitive memory tools."""

from __future__ import annotations

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

from backend.api.deps import AgentMindContainer, get_container
from backend.config import settings
from backend.engine.extractor import compute_confidence_score, compute_importance_score, extract_keywords
from backend.engine.security import mask_sensitive_data, sanitize_text
from backend.schemas.cognitive import FeedbackRequest
from backend.schemas.memory import (
    AccessScope,
    MemoryDNA,
    MemoryType,
    RetentionPolicy,
    StorageTier,
)
from backend.schemas.query import ChatRequest

mcp = MCPServer("AgentMind")


def _authorize(api_key: str, user_id: str, container: AgentMindContainer) -> str:
    """Enforce API-key authentication when configured and return validated user_id."""
    valid_keys = settings.parsed_api_keys()
    if settings.require_auth or valid_keys:
        if not api_key or api_key not in valid_keys:
            container.audit.log(
                user_id=user_id or "unknown",
                action="mcp_auth",
                resource_type="mcp_tool",
                outcome="denied",
            )
            raise PermissionError("Unauthorized MCP request: invalid or missing api_key.")
    clean_user = (user_id or "default_user").strip()
    if not clean_user:
        raise ValueError("user_id is required")
    return clean_user


@mcp.tool()
def memory_retain(
    content: str,
    user_id: str = "default_user",
    session_id: str = "mcp_session",
    memory_type: str = "semantic",
    storage_tier: str = "L3",
    retention_policy: str = "reinforced",
    pinned: bool = False,
    api_key: str = "",
) -> dict:
    """Store a cognitive memory with Memory DNA validation, NER extraction, and Knowledge Graph linking."""
    container = get_container()
    uid = _authorize(api_key, user_id, container)
    sanitized, _ = sanitize_text(content)
    masked, redacted = mask_sensitive_data(sanitized)
    mtype = MemoryType(memory_type)
    tier = StorageTier(storage_tier)
    ret = RetentionPolicy(retention_policy)

    cand = MemoryDNA(
        user_id=uid,
        session_id=session_id,
        content=masked,
        memory_type=mtype,
        storage_tier=tier,
        retention_policy=ret,
        access_scope=AccessScope.USER,
        importance_score=compute_importance_score(masked, mtype, pinned=pinned),
        confidence_score=compute_confidence_score("explicit_user"),
        pinned=pinned,
        related_entities=[e["name"] for e in container.ner.extract(masked)],
        keywords=extract_keywords(masked),
        embedding=container.embedder.embed(masked),
        embedding_model_version=container.embedder.model_version,
        source_references=["mcp:memory_retain"],
        origin_kind="explicit_user",
        metadata={"sensitive_redacted": redacted},
    )
    mutation = container.lifecycle.ingest_candidate(cand)
    container.twin.get_or_build(uid)
    return mutation.model_dump(mode="json")


@mcp.tool()
def memory_recall(
    query: str,
    user_id: str = "default_user",
    session_id: str = "mcp_session",
    include_historical: bool = False,
    api_key: str = "",
) -> dict:
    """Run the full 14-step cognitive query resolution and grounded recall workflow."""
    container = get_container()
    uid = _authorize(api_key, user_id, container)
    resp = container.orchestrator.process_chat(
        ChatRequest(
            user_id=uid,
            session_id=session_id,
            message=query,
            include_historical=include_historical,
        )
    )
    return {
        "trace_id": resp.trace_id,
        "routing_status": resp.routing_status.value,
        "answer": resp.answer,
        "retrieved_memory_ids": resp.evidence.retrieved_memory_ids,
        "graph_paths": resp.evidence.graph_paths,
        "limitations": resp.evidence.limitations,
    }


@mcp.tool()
def memory_search(
    query: str,
    user_id: str = "default_user",
    session_id: str = "mcp_session",
    top_k: int = 8,
    include_historical: bool = False,
    api_key: str = "",
) -> dict:
    """Search memories using 6-channel hybrid retrieval (Semantic, BM25, Entity, Graph, Temporal, Hierarchical)."""
    container = get_container()
    uid = _authorize(api_key, user_id, container)
    items, graph_facts, ep_summaries, tokens_used = container.retriever.retrieve(
        user_id=uid,
        session_id=session_id,
        query=query,
        top_k=top_k,
        include_historical=include_historical,
        episodes=container.episodic.list_episodes(uid, limit=25),
    )
    return {
        "count": len(items),
        "tokens_used": tokens_used,
        "items": [it.model_dump(mode="json") for it in items],
        "graph_facts": graph_facts,
        "episode_summaries": ep_summaries,
    }


@mcp.tool()
def memory_update(
    memory_id: str,
    user_id: str = "default_user",
    content: str | None = None,
    pinned: bool | None = None,
    storage_tier: str | None = None,
    api_key: str = "",
) -> dict:
    """Update an existing Memory DNA record's content, pin state, or storage tier."""
    container = get_container()
    uid = _authorize(api_key, user_id, container)
    updates = {}
    if content is not None:
        sanitized, _ = sanitize_text(content)
        masked, _ = mask_sensitive_data(sanitized)
        updates["content"] = masked
    if pinned is not None:
        updates["pinned"] = pinned
    if storage_tier is not None:
        updates["storage_tier"] = StorageTier(storage_tier).value
    updated = container.lifecycle.update_memory(uid, memory_id, updates)
    if not updated:
        return {"error": "Memory not found", "memory_id": memory_id}
    container.twin.get_or_build(uid)
    return updated.model_dump(mode="json", exclude={"embedding"})


@mcp.tool()
def memory_reflect(
    trace_id: str,
    rating: str = "incorrect",
    correction_text: str | None = None,
    target_memory_id: str | None = None,
    user_id: str = "default_user",
    session_id: str = "mcp_session",
    api_key: str = "",
) -> dict:
    """Submit interaction feedback or correction to trigger evidence-backed Reflection Engine learning."""
    container = get_container()
    uid = _authorize(api_key, user_id, container)
    res = container.reflection.process_feedback(
        FeedbackRequest(
            user_id=uid,
            session_id=session_id,
            trace_id=trace_id,
            rating=rating,
            correction_text=correction_text,
            target_memory_id=target_memory_id,
        )
    )
    container.twin.get_or_build(uid)
    return res


@mcp.tool()
def memory_profile(
    user_id: str = "default_user",
    custom_notes: str | None = None,
    api_key: str = "",
) -> dict:
    """Read or update the structured Digital Twin profile (distinguishing confirmed facts from inferences)."""
    container = get_container()
    uid = _authorize(api_key, user_id, container)
    if custom_notes is not None:
        twin = container.twin.update_manual_fields(uid, custom_notes=custom_notes)
    else:
        twin = container.twin.get_or_build(uid)
    return twin.model_dump(mode="json")


@mcp.tool()
def memory_forget(
    memory_id: str,
    user_id: str = "default_user",
    hard_delete: bool = True,
    api_key: str = "",
) -> dict:
    """Explicitly forget a memory and cascade deletion across FAISS vectors, Knowledge Graph edges, and derived records."""
    container = get_container()
    uid = _authorize(api_key, user_id, container)
    result = container.lifecycle.delete_memory(uid, memory_id, hard_delete=hard_delete)
    container.twin.get_or_build(uid)
    return {"deleted": memory_id, **result}


@mcp.tool()
def memory_health(
    user_id: str = "default_user",
    api_key: str = "",
) -> dict:
    """Return real-time Memory Health metrics, latency percentiles, and maintenance recommendations."""
    container = get_container()
    uid = _authorize(api_key, user_id, container)
    return container.health.build_report(uid).model_dump(mode="json")


if __name__ == "__main__":
    mcp.run()
