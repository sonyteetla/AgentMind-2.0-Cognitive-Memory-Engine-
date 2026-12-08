"""Temporal Knowledge Graph entity, relation, and contradiction schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from backend.schemas.memory import new_id, utc_now


class KGEntity(BaseModel):
    """Canonical entity node in the Temporal Knowledge Graph."""

    entity_id: str = Field(default_factory=lambda: new_id("ent"))
    user_id: str
    canonical_name: str
    entity_type: str = "CONCEPT"
    aliases: list[str] = Field(default_factory=list)
    mention_count: int = 1
    first_seen: datetime = Field(default_factory=utc_now)
    last_seen: datetime = Field(default_factory=utc_now)
    source_memory_ids: list[str] = Field(default_factory=list)


class KGRelation(BaseModel):
    """Subject-Predicate-Object edge with bi-temporal validity."""

    relation_id: str = Field(default_factory=lambda: new_id("rel"))
    user_id: str
    subject_id: str
    subject_name: str
    predicate: str
    object_id: str
    object_name: str
    fact_text: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source_memory_id: str
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: datetime | None = None
    recorded_at: datetime = Field(default_factory=utc_now)
    invalidated_at: datetime | None = None
    superseded_by_id: str | None = None
    is_current: bool = True


class ContradictionRecord(BaseModel):
    """Detected or resolved contradiction between temporal facts."""

    contradiction_id: str = Field(default_factory=lambda: new_id("con"))
    user_id: str
    subject_name: str
    predicate: str
    old_relation_id: str
    old_fact_text: str
    new_relation_id: str
    new_fact_text: str
    resolution_status: str = "superseded"  # superseded | unresolved
    detected_at: datetime = Field(default_factory=utc_now)


class GraphResponse(BaseModel):
    """Graph payload for API and frontend visualization."""

    entities: list[KGEntity] = Field(default_factory=list)
    relations: list[KGRelation] = Field(default_factory=list)
    contradictions: list[ContradictionRecord] = Field(default_factory=list)
