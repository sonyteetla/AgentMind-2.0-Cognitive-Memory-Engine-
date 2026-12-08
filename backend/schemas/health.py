"""Memory Health Dashboard and Evaluation Benchmark schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.memory import utc_now


class HealthRecommendation(BaseModel):
    """Actionable maintenance recommendation surfaced on the Memory Health Dashboard."""

    recommendation_id: str
    severity: str  # info | warning | critical
    title: str
    description: str
    action_key: str  # consolidate | resolve_contradictions | merge_duplicates | prune_expired | validate_lessons
    affected_count: int = 0


class MemoryHealthReport(BaseModel):
    """Real-time measurable memory health metrics."""

    user_id: str
    storage_backend: str
    total_active_memories: int
    total_memories_all_states: int
    memory_type_distribution: dict[str, int]
    storage_tier_distribution: dict[str, int]
    retention_policy_distribution: dict[str, int]
    duplicate_candidates: int
    unresolved_contradictions: int
    superseded_facts_count: int
    expired_memories: int
    stale_memories: int
    pinned_memories: int
    confidence_distribution: dict[str, int]
    retrieval_success_rate: float
    avg_retrieval_latency_ms: float
    p95_retrieval_latency_ms: float
    memory_utilization_rate: float
    feedback_outcomes: dict[str, int]
    recommendations: list[HealthRecommendation] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=utc_now)


class BenchmarkComparison(BaseModel):
    """Measured metrics for one architecture baseline."""

    system_name: str
    retrieval_precision: float
    recall_at_5: float
    answer_grounding: float
    avg_latency_ms: float
    avg_context_tokens: float
    cases_evaluated: int


class BenchmarkReport(BaseModel):
    """Full reproducible evaluation benchmark results."""

    run_id: str
    generated_at: datetime = Field(default_factory=utc_now)
    dataset_size: int
    comparisons: list[BenchmarkComparison]
    notes: list[str] = Field(default_factory=list)
    per_case_summary: list[dict[str, Any]] = Field(default_factory=list)
