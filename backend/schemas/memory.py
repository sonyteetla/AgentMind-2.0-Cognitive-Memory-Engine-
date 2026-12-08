"""Memory DNA, cognitive memory types, storage tiers, and lifecycle schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a prefixed unique identifier."""
    return f"{prefix}_{uuid4().hex[:16]}"


class MemoryType(str, Enum):
    """Six cognitive memory types."""

    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    REFLECTIVE = "reflective"
    PROFILE = "profile"


class StorageTier(str, Enum):
    """Four logical memory storage tiers."""

    L1 = "L1"  # Working memory
    L2 = "L2"  # Short-term memory
    L3 = "L3"  # Long-term memory
    L4 = "L4"  # Consolidated knowledge


class RetentionPolicy(str, Enum):
    """Adaptive memory retention policies."""

    PERMANENT = "permanent"
    TEMPORARY = "temporary"
    EPHEMERAL = "ephemeral"
    REINFORCED = "reinforced"
    ARCHIVED = "archived"


class AccessScope(str, Enum):
    """Access visibility boundaries."""

    SESSION = "session"
    USER = "user"
    PROJECT = "project"
    SHARED = "shared"


class MemoryStatus(str, Enum):
    """Lifecycle status of a memory record."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"
    EXPIRED = "expired"
    DELETED = "deleted"


class LifecycleAction(str, Enum):
    """Intelligent memory management actions."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    MERGE = "MERGE"
    SUPERSEDE = "SUPERSEDE"
    ARCHIVE = "ARCHIVE"
    DELETE = "DELETE"
    IGNORE = "IGNORE"


class MemoryDNA(BaseModel):
    """Structured Memory DNA metadata required for every persistent memory."""

    memory_id: str = Field(default_factory=lambda: new_id("mem"))
    user_id: str
    session_id: str = "default"
    content: str
    memory_type: MemoryType = MemoryType.EPISODIC
    category: str = "general"
    storage_tier: StorageTier = StorageTier.L2
    retention_policy: RetentionPolicy = RetentionPolicy.REINFORCED
    access_scope: AccessScope = AccessScope.USER

    # Independently computed DNA scores
    importance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence_score: float = Field(default=0.75, ge=0.0, le=1.0)
    freshness_score: float = Field(default=1.0, ge=0.0, le=1.0)

    source_references: list[str] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: datetime | None = None
    expires_at: datetime | None = None

    access_count: int = Field(default=0, ge=0)
    last_accessed_at: datetime | None = None
    version: int = Field(default=1, ge=1)
    status: MemoryStatus = MemoryStatus.ACTIVE
    pinned: bool = False

    related_entities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    embedding: list[float] = Field(default_factory=list)
    embedding_model_version: str = "hash-384-v1"
    access_permissions: list[str] = Field(default_factory=list)
    superseded_memory_ids: list[str] = Field(default_factory=list)
    superseded_by_id: str | None = None
    derived_from_ids: list[str] = Field(default_factory=list)
    episode_id: str | None = None
    origin_kind: str = "extracted"  # explicit_user | extracted | correction | reflection | consolidated
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryRecord(MemoryDNA):
    """API-facing memory record (optionally omitting raw embedding vector)."""

    pass


class MemoryCreateRequest(BaseModel):
    """Explicit memory retention request."""

    user_id: str = "default_user"
    session_id: str = "default"
    content: str = Field(min_length=1, max_length=8000)
    memory_type: MemoryType = MemoryType.SEMANTIC
    category: str = "general"
    storage_tier: StorageTier = StorageTier.L3
    retention_policy: RetentionPolicy = RetentionPolicy.REINFORCED
    access_scope: AccessScope = AccessScope.USER
    importance_score: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    pinned: bool = False
    expires_in_hours: float | None = Field(default=None, gt=0)
    source_references: list[str] = Field(default_factory=list)
    access_permissions: list[str] = Field(default_factory=list)


class MemoryUpdateRequest(BaseModel):
    """Partial update / pin / lifecycle mutation request."""

    content: str | None = Field(default=None, min_length=1, max_length=8000)
    memory_type: MemoryType | None = None
    category: str | None = None
    storage_tier: StorageTier | None = None
    retention_policy: RetentionPolicy | None = None
    importance_score: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    pinned: bool | None = None
    status: MemoryStatus | None = None


class MemorySearchRequest(BaseModel):
    """Hybrid memory search request."""

    user_id: str = "default_user"
    session_id: str = "default"
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=50)
    token_budget: int = Field(default=1800, ge=100, le=16000)
    memory_types: list[MemoryType] | None = None
    storage_tiers: list[StorageTier] | None = None
    include_archived: bool = False
    include_historical: bool = False
    time_start: datetime | None = None
    time_end: datetime | None = None
    requester_roles: list[str] = Field(default_factory=list)


class MemoryMutation(BaseModel):
    """Record of a lifecycle decision applied during ingestion/update."""

    action: LifecycleAction
    memory_id: str | None = None
    target_memory_id: str | None = None
    reason: str
    similarity: float | None = None
    timestamp: datetime = Field(default_factory=utc_now)
