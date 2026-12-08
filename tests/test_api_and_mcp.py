"""End-to-end FastAPI, MCP Server, and Benchmark Harness tests."""

from __future__ import annotations

import pytest

from backend import mcp_server
from benchmarks.run_benchmarks import run_full_benchmark


def test_fastapi_end_to_end_flows(api_client):
    # Health
    h = api_client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # Retain via REST
    c = api_client.post(
        "/api/memories",
        json={
            "user_id": "api_user",
            "content": "AgentMind uses NetworkX for temporal graph traversal.",
            "memory_type": "semantic",
            "storage_tier": "L3",
            "pinned": True,
        },
    )
    assert c.status_code == 200
    mem_id = c.json()["memory"]["memory_id"]

    # Chat recall + XAI evidence
    chat = api_client.post(
        "/api/chat",
        json={"user_id": "api_user", "session_id": "s1", "message": "What does AgentMind use for graph traversal?"},
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["routing_status"] == "SUCCESS"
    assert mem_id in body["evidence"]["retrieved_memory_ids"]

    # Health dashboard, Twin, Analytics, Graph, Episodes, Workflows
    assert api_client.get("/api/health-dashboard?user_id=api_user").status_code == 200
    assert api_client.get("/api/twin?user_id=api_user").status_code == 200
    assert api_client.get("/api/analytics?user_id=api_user").status_code == 200
    assert api_client.get("/api/graph?user_id=api_user").status_code == 200
    assert api_client.get("/api/episodes?user_id=api_user").status_code == 200
    assert api_client.get("/api/workflows?user_id=api_user").status_code == 200


def test_mcp_tools_and_auth(isolated_container, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(mcp_server, "get_container", lambda: isolated_container)

    retain = mcp_server.memory_retain(
        content="User prefers FastAPI and pytest.",
        user_id="mcp_user",
    )
    assert retain["action"] == "ADD"

    recall = mcp_server.memory_recall(query="What does User prefer?", user_id="mcp_user")
    assert recall["routing_status"] == "SUCCESS"
    assert "FastAPI" in recall["answer"]

    search = mcp_server.memory_search(query="pytest", user_id="mcp_user")
    assert search["count"] >= 1

    prof = mcp_server.memory_profile(user_id="mcp_user")
    assert prof["user_id"] == "mcp_user"

    health = mcp_server.memory_health(user_id="mcp_user")
    assert health["total_active_memories"] >= 1

    forget = mcp_server.memory_forget(memory_id=retain["memory_id"], user_id="mcp_user")
    assert forget["memories_removed"] == 1


def test_benchmark_harness_runs_real_comparisons():
    report = run_full_benchmark()
    assert len(report.comparisons) == 4
    full = report.comparisons[-1]
    no_mem = report.comparisons[0]
    assert full.recall_at_5 > no_mem.recall_at_5
    assert full.answer_grounding > no_mem.answer_grounding
