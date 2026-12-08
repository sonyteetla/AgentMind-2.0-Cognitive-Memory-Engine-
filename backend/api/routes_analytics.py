"""Health, Enterprise Analytics, Memory Health Dashboard, Settings, Audit, and Benchmarks."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from backend.api.deps import AgentMindContainer, get_container, resolve_authorized_user
from backend.ml.llm_provider import create_llm_provider
from benchmarks.run_benchmarks import run_full_benchmark

router = APIRouter(prefix="/api", tags=["analytics-health-settings"])


class SettingsPatch(BaseModel):
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_base_url: str | None = None
    context_token_budget: int | None = None
    ambiguity_delta: float | None = None


@router.get("/health")
def system_health(container: AgentMindContainer = Depends(get_container)) -> dict:
    return {
        "status": "ok",
        "app_name": container.settings.app_name,
        "storage_backend": container.doc_store.backend_name,
        "embedding_backend": container.embedder.active_backend,
        "embedding_model_version": container.embedder.model_version,
        "ner_backend": container.ner.backend,
        "llm_provider": container.llm.provider_name,
    }


@router.get("/health-dashboard")
def memory_health_dashboard(
    user_id: str = "default_user",
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    return container.health.build_report(effective_user).model_dump(mode="json")


@router.post("/health-dashboard/action/{action_key}")
def execute_health_action(
    action_key: str,
    user_id: str = "default_user",
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    if action_key == "merge_duplicates":
        return {"action": action_key, **container.health.merge_duplicates(user_id)}
    if action_key in {"consolidate", "prune_expired"}:
        return {"action": action_key, **container.lifecycle.run_maintenance(user_id)}
    if action_key == "validate_lessons":
        lessons = container.reflection.list_lessons(user_id)
        validated = 0
        for les in lessons:
            if les.status == "candidate" and les.supporting_count >= 1:
                container.reflection.validate_lesson(user_id, les.lesson_id, approve=True)
                validated += 1
        return {"action": action_key, "validated": validated}
    return {"action": action_key, "status": "no_op"}


@router.get("/analytics")
def enterprise_analytics(
    user_id: str = "default_user",
    auth_user: str = Depends(resolve_authorized_user),
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    effective_user = auth_user if user_id == "default_user" and auth_user != "default_user" else user_id
    health = container.health.build_report(effective_user)
    traces = container.doc_store.find_many(
        "decision_traces",
        {"user_id": effective_user},
        sort=[("created_at", 1)],
        limit=200,
    )
    routing_counts: dict[str, int] = {}
    channel_counts: dict[str, int] = {}
    latency_series: list[dict] = []
    for idx, tr in enumerate(traces):
        rs = tr.get("routing_status", "SUCCESS")
        routing_counts[rs] = routing_counts.get(rs, 0) + 1
        ev = tr.get("evidence", {})
        for ch in ev.get("retrieval_methods_used", []):
            channel_counts[ch] = channel_counts.get(ch, 0) + 1
        latency_series.append(
            {
                "turn": idx + 1,
                "latency_ms": tr.get("total_duration_ms", 0.0),
                "tokens": ev.get("token_budget_used", 0),
                "status": rs,
            }
        )

    return {
        "summary": {
            "total_active_memories": health.total_active_memories,
            "total_queries": len(traces),
            "retrieval_success_rate": health.retrieval_success_rate,
            "avg_latency_ms": health.avg_retrieval_latency_ms,
            "p95_latency_ms": health.p95_retrieval_latency_ms,
            "episodes_count": len(container.episodic.list_episodes(effective_user, limit=500)),
            "kg_entities": len(container.kg._store.list_entities(effective_user)),
            "kg_relations": len(container.kg._store.list_relations(effective_user, include_historical=True)),
        },
        "routing_distribution": [{"name": k, "value": v} for k, v in routing_counts.items()],
        "channel_usage": [{"name": k, "value": v} for k, v in channel_counts.items()],
        "memory_types": [{"name": k, "value": v} for k, v in health.memory_type_distribution.items()],
        "storage_tiers": [{"name": k, "value": v} for k, v in health.storage_tier_distribution.items()],
        "latency_series": latency_series[-30:],
    }


@router.get("/settings")
def get_runtime_settings(container: AgentMindContainer = Depends(get_container)) -> dict:
    cfg = container.settings
    return {
        "storage_backend": container.doc_store.backend_name,
        "embedding_backend": container.embedder.active_backend,
        "embedding_model": cfg.embedding_model,
        "ner_backend": container.ner.backend,
        "llm_provider": container.llm.provider_name,
        "llm_model": cfg.llm_model,
        "llm_base_url": cfg.llm_base_url,
        "has_api_key": bool(cfg.llm_api_key),
        "context_token_budget": cfg.context_token_budget,
        "ambiguity_delta": cfg.ambiguity_delta,
        "require_auth": cfg.require_auth,
    }


@router.patch("/settings")
def update_runtime_settings(
    payload: SettingsPatch,
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    cfg = container.settings
    if payload.context_token_budget is not None:
        cfg.context_token_budget = max(200, min(16000, payload.context_token_budget))
    if payload.ambiguity_delta is not None:
        cfg.ambiguity_delta = max(0.01, min(0.8, payload.ambiguity_delta))
    if payload.llm_provider in {"local_rule", "ollama", "openai_compatible"}:
        cfg.llm_provider = payload.llm_provider  # type: ignore[assignment]
    if payload.llm_model is not None:
        cfg.llm_model = payload.llm_model
    if payload.llm_base_url is not None:
        cfg.llm_base_url = payload.llm_base_url
    container.llm = create_llm_provider(
            provider=cfg.llm_provider,
            model=cfg.llm_model,
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    container.orchestrator.set_llm_provider(container.llm)
    return get_runtime_settings(container)


@router.get("/audit")
def list_audit_logs(
    user_id: str = "default_user",
    limit: int = 100,
    container: AgentMindContainer = Depends(get_container),
) -> dict:
    logs = container.audit.list_logs(user_id=user_id, limit=limit)
    return {"user_id": user_id, "logs": [l.model_dump(mode="json") for l in logs]}


@router.post("/benchmarks/run")
def execute_benchmarks(container: AgentMindContainer = Depends(get_container)) -> dict:
    report = run_full_benchmark(save_to_dir=container.settings.data_dir)
    container.doc_store.insert_one("benchmarks", report.model_dump(mode="json"))
    return report.model_dump(mode="json")


@router.get("/benchmarks/latest")
def get_latest_benchmark(container: AgentMindContainer = Depends(get_container)) -> dict:
    rows = container.doc_store.find_many("benchmarks", {}, sort=[("generated_at", -1)], limit=1)
    if rows:
        return rows[0]
    return {"status": "not_run_yet", "comparisons": []}
