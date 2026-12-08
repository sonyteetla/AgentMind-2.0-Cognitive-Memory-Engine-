"""Tests for cross-session persistence, semantic+BM25 retrieval, NER, multi-intent, ambiguity, and lifecycle."""

from __future__ import annotations

from datetime import timedelta

from backend.schemas.memory import (
    MemoryCreateRequest,
    MemoryDNA,
    MemoryStatus,
    MemoryType,
    RetentionPolicy,
    StorageTier,
    utc_now,
)
from backend.schemas.query import ChatRequest, RoutingStatus


def test_cross_session_persistence_and_semantic_keyword_retrieval(isolated_container):
    c = isolated_container
    # Session 1 stores a declarative preference + exact error code episode
    r1 = c.orchestrator.process_chat(
        ChatRequest(
            user_id="alice",
            session_id="sess_1",
            message="I completed my Java project yesterday, and from now on I want to focus on Python and AI.",
        )
    )
    assert r1.routing_status in {RoutingStatus.SUCCESS, RoutingStatus.MEMORY_UPDATE, RoutingStatus.NO_EVIDENCE}

    c.orchestrator.process_chat(
        ChatRequest(
            user_id="alice",
            session_id="sess_1",
            message="Note that yesterday's deployment failed due to ERR-9042 missing REDIS_URL.",
        )
    )

    # Session 2 recalls across sessions via semantic + BM25 hybrid retrieval
    items, _, _, tokens = c.retriever.retrieve(
        user_id="alice",
        session_id="sess_2",
        query="ERR-9042 deployment",
        top_k=5,
    )
    assert any("ERR-9042" in it.content for it in items)
    assert tokens > 0

    goal_items, _, _, _ = c.retriever.retrieve(
        user_id="alice",
        session_id="sess_2",
        query="What programming language do I want to focus on?",
        top_k=5,
    )
    assert any("Python" in it.content for it in goal_items)


def test_entity_extraction_and_multi_intent_decomposition(isolated_container):
    c = isolated_container
    entities = c.ner.extract("AgentMind uses MongoDB, FastAPI, and NetworkX.")
    names = {e["name"].lower() for e in entities}
    assert {"agentmind", "mongodb", "fastapi", "networkx"}.issubset(names)

    resp = c.orchestrator.process_chat(
        ChatRequest(
            user_id="bob",
            session_id="s1",
            message="Remember that I prefer concise Python functions; What are my programming preferences?",
        )
    )
    assert resp.routing_status == RoutingStatus.MULTI_INTENT
    assert len(resp.sub_answers) == 2
    assert "concise" in resp.answer.lower()


def test_ambiguity_and_out_of_scope_detection(isolated_container):
    c = isolated_container
    amb = c.orchestrator.process_chat(
        ChatRequest(user_id="carol", session_id="s1", message="Fix it")
    )
    assert amb.routing_status == RoutingStatus.AMBIGUOUS

    oos = c.orchestrator.process_chat(
        ChatRequest(user_id="carol", session_id="s1", message="Order a pepperoni pizza to my house")
    )
    assert oos.routing_status == RoutingStatus.OUT_OF_SCOPE


def test_duplicate_detection_and_merge(isolated_container):
    c = isolated_container
    m1 = MemoryDNA(
        user_id="dave",
        session_id="s1",
        content="AgentMind uses MongoDB for persistent memory storage.",
        memory_type=MemoryType.SEMANTIC,
        storage_tier=StorageTier.L3,
        embedding=c.embedder.embed("AgentMind uses MongoDB for persistent memory storage."),
    )
    m2 = MemoryDNA(
        user_id="dave",
        session_id="s2",
        content="AgentMind uses MongoDB for persistent memory storage.",
        memory_type=MemoryType.SEMANTIC,
        storage_tier=StorageTier.L3,
        embedding=c.embedder.embed("AgentMind uses MongoDB for persistent memory storage."),
    )
    mut1 = c.lifecycle.ingest_candidate(m1)
    mut2 = c.lifecycle.ingest_candidate(m2)
    assert mut1.action.value == "ADD"
    assert mut2.action.value == "MERGE"
    assert len(c.lifecycle.list_memories("dave")) == 1


def test_memory_expiration_pinned_protection_and_cascading_deletion(isolated_container):
    c = isolated_container
    expired_mem = MemoryDNA(
        user_id="eve",
        session_id="s1",
        content="Temporary build token reminder for today.",
        memory_type=MemoryType.WORKING,
        storage_tier=StorageTier.L1,
        retention_policy=RetentionPolicy.TEMPORARY,
        expires_at=utc_now() - timedelta(hours=2),
        embedding=c.embedder.embed("Temporary build token reminder for today."),
    )
    pinned_mem = MemoryDNA(
        user_id="eve",
        session_id="s1",
        content="Pinned core requirement: Never skip pytest before release.",
        memory_type=MemoryType.PROCEDURAL,
        storage_tier=StorageTier.L3,
        retention_policy=RetentionPolicy.TEMPORARY,
        pinned=True,
        created_at=utc_now() - timedelta(days=365),
        updated_at=utc_now() - timedelta(days=365),
        embedding=c.embedder.embed("Pinned core requirement: Never skip pytest before release."),
    )
    c.lifecycle.ingest_candidate(expired_mem)
    c.lifecycle.ingest_candidate(pinned_mem)

    maint = c.lifecycle.run_maintenance("eve")
    assert maint["expired"] == 1
    active = c.lifecycle.list_memories("eve")
    assert len(active) == 1
    assert active[0].memory_id == pinned_mem.memory_id

    # Explicit cascading deletion removes record, vector, and KG references
    del_res = c.lifecycle.delete_memory("eve", pinned_mem.memory_id, hard_delete=True)
    assert del_res["memories_removed"] == 1
    assert del_res["vectors_removed"] == 1
    assert c.lifecycle.get_memory("eve", pinned_mem.memory_id) is None
