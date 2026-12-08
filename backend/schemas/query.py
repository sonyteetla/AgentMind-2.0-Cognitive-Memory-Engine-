"""Query resolution, routing statuses, workflow traces, and XAI schemas."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.memory import MemoryMutation, MemoryType, StorageTier, new_id, utc_now


class RoutingStatus(str, Enum):
    """Supported cognitive query routing statuses."""

    SUCCESS = "SUCCESS"
    AMBIGUOUS = "AMBIGUOUS"
    MULTI_INTENT = "MULTI_INTENT"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    NO_EVIDENCE = "NO_EVIDENCE"
    MEMORY_UPDATE = "MEMORY_UPDATE"


class QueryResolution(BaseModel):
    """Result of the intelligent query resolution pipeline."""

    raw_query: str
    sanitized_query: str
    resolved_query: str
    intent: str
    routing_status: RoutingStatus
    confidence: float | None = None
    confidence_calibrated: bool = False
    probability_margin: float | None = None
    outlier_score: float | None = None
    lof_active: bool = False
    entities: list[dict[str, str]] = Field(default_factory=list)
    sub_intents: list[str] = Field(default_factory=list)
    temporal_intent: str | None = None  # current | historical | range
    ambiguity_reason: str | None = None
    clarification_prompt: str | None = None
    pronoun_rewrites: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class RetrievedMemoryItem(BaseModel):
    """Single retrieved memory item with retrieval channel scores for XAI."""

    memory_id: str
    content: str
    memory_type: MemoryType
    storage_tier: StorageTier
    category: str
    importance_score: float
    confidence_score: float
    freshness_score: float
    rrf_score: float
    rerank_score: float
    channels: list[str] = Field(default_factory=list)
    channel_scores: dict[str, float] = Field(default_factory=dict)
    source_references: list[str] = Field(default_factory=list)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    pinned: bool = False


class WorkflowStepTrace(BaseModel):
    """Telemetry for a single step in the 14-step agentic workflow."""

    step_name: str
    status: str  # completed | skipped | failed | retried
    duration_ms: float
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class ExplainabilityEvidence(BaseModel):
    """Factual XAI execution trace (never fabricated LLM reasoning)."""

    trace_id: str = Field(default_factory=lambda: new_id("tr"))
    retrieved_memory_ids: list[str] = Field(default_factory=list)
    retrieved_items: list[RetrievedMemoryItem] = Field(default_factory=list)
    retrieval_methods_used: list[str] = Field(default_factory=list)
    graph_paths: list[str] = Field(default_factory=list)
    episode_summaries_used: list[str] = Field(default_factory=list)
    predictive_prefetched_ids: list[str] = Field(default_factory=list)
    routing_decision: RoutingStatus = RoutingStatus.SUCCESS
    intent: str = "general_query"
    confidence: float | None = None
    confidence_calibrated: bool = False
    workflow_decisions: list[str] = Field(default_factory=list)
    memory_mutations: list[MemoryMutation] = Field(default_factory=list)
    processing_time_ms: float = 0.0
    token_budget_used: int = 0
    token_budget_limit: int = 1800
    llm_provider_used: str = "local_rule"
    limitations: list[str] = Field(default_factory=list)


class WorkflowTrace(BaseModel):
    """Persisted full workflow execution record."""

    trace_id: str = Field(default_factory=lambda: new_id("wf"))
    user_id: str
    session_id: str
    raw_query: str
    resolved_query: str
    routing_status: RoutingStatus
    intent: str
    steps: list[WorkflowStepTrace] = Field(default_factory=list)
    total_duration_ms: float = 0.0
    retrieval_retries: int = 0
    evidence: ExplainabilityEvidence
    created_at: datetime = Field(default_factory=utc_now)


class ChatRequest(BaseModel):
    """Primary interaction payload."""

    user_id: str = "default_user"
    session_id: str = "default"
    message: str = Field(min_length=1, max_length=8000)
    requester_roles: list[str] = Field(default_factory=list)
    token_budget: int | None = Field(default=None, ge=100, le=16000)
    include_historical: bool = False


class ChatResponse(BaseModel):
    """Primary interaction response with grounded answer and XAI evidence."""

    trace_id: str
    user_id: str
    session_id: str
    answer: str
    routing_status: RoutingStatus
    resolution: QueryResolution
    evidence: ExplainabilityEvidence
    workflow_steps: list[WorkflowStepTrace]
    sub_answers: list[dict[str, Any]] = Field(default_factory=list)
