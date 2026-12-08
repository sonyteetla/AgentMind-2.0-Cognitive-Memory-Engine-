"""Episodic, Reflection Engine, Digital Twin, and Audit schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from backend.schemas.memory import new_id, utc_now


class EpisodeRecord(BaseModel):
    """Segmented conversation episode inspired by Nemori & ChatIndex."""

    episode_id: str = Field(default_factory=lambda: new_id("ep"))
    user_id: str
    session_id: str
    title: str
    topic: str
    summary: str
    turn_ids: list[str] = Field(default_factory=list)
    memory_ids: list[str] = Field(default_factory=list)
    entity_names: list[str] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime = Field(default_factory=utc_now)
    consolidated: bool = False


class TopicNode(BaseModel):
    """Hierarchical topic node grouping related episodes."""

    topic: str
    episode_count: int
    episode_ids: list[str] = Field(default_factory=list)
    latest_summary: str = ""
    last_updated: datetime = Field(default_factory=utc_now)


class ReflectionLesson(BaseModel):
    """Evidence-backed reflective lesson generated from experience replay."""

    lesson_id: str = Field(default_factory=lambda: new_id("les"))
    user_id: str
    trigger_type: str  # user_correction | retrieval_failure | no_evidence | success_reinforcement
    source_trace_id: str
    problem_summary: str
    candidate_lesson: str
    evidence_memory_ids: list[str] = Field(default_factory=list)
    supporting_count: int = 1
    contradicting_count: int = 0
    status: str = "candidate"  # candidate | validated | rejected
    retrieval_boost_keywords: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    validated_at: datetime | None = None


class DigitalTwinProfile(BaseModel):
    """Structured, editable Digital Twin separating confirmed facts from inferences."""

    user_id: str
    display_name: str = "User"
    confirmed_preferences: list[str] = Field(default_factory=list)
    confirmed_goals: list[str] = Field(default_factory=list)
    confirmed_skills: list[str] = Field(default_factory=list)
    active_projects: list[str] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    historical_roles: list[str] = Field(default_factory=list)
    current_role: str | None = None
    inferred_interests: list[str] = Field(default_factory=list)
    predictive_focus_topics: list[str] = Field(default_factory=list)
    custom_notes: str = ""
    updated_at: datetime = Field(default_factory=utc_now)


class FeedbackRequest(BaseModel):
    """User feedback / correction submitted against an interaction trace."""

    user_id: str = "default_user"
    session_id: str = "default"
    trace_id: str
    rating: str  # helpful | incorrect | outdated | missing_context
    correction_text: str | None = None
    target_memory_id: str | None = None


class AuditLogEntry(BaseModel):
    """Structured security and mutation audit event."""

    audit_id: str = Field(default_factory=lambda: new_id("aud"))
    user_id: str
    actor: str = "system"
    action: str
    resource_type: str
    resource_id: str | None = None
    outcome: str = "allowed"  # allowed | denied | blocked
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)
