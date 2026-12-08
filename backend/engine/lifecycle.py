"""Adaptive memory lifecycle manager: ADD/UPDATE/MERGE/SUPERSEDE/ARCHIVE/DELETE/IGNORE, decay, and consolidation."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from backend.config import settings
from backend.engine.facts import fact_key, normalize
from backend.engine.security import AuditLogger
from backend.engine.temporal_kg import TemporalKnowledgeGraph
from backend.ml.embeddings import EmbeddingEngine
from backend.schemas.memory import (
    LifecycleAction,
    MemoryDNA,
    MemoryMutation,
    MemoryStatus,
    MemoryType,
    RetentionPolicy,
    StorageTier,
    utc_now,
)
from backend.storage.document_store import DocumentStore
from backend.storage.vector_store import VectorStore


class MemoryLifecycleManager:
    """Manages persistence, deduplication, reinforcement, decay, consolidation, and cascading deletion."""

    COLLECTION = "memories"

    def __init__(
        self,
        doc_store: DocumentStore,
        vector_store: VectorStore,
        embedder: EmbeddingEngine,
        kg: TemporalKnowledgeGraph,
        audit: AuditLogger,
    ) -> None:
        self._store = doc_store
        self._vectors = vector_store
        self._embedder = embedder
        self._kg = kg
        self._audit = audit

    def compute_freshness(self, record: MemoryDNA, now: datetime | None = None) -> float:
        """Compute time + reinforcement decay score in [0, 1]. Pinned/permanent stay fresh."""
        if record.pinned or record.retention_policy == RetentionPolicy.PERMANENT:
            return 1.0
        now_dt = now or utc_now()
        ref = record.last_accessed_at or record.updated_at or record.created_at
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (now_dt - ref).total_seconds() / 86400.0)
        half_life = settings.default_decay_half_life_days * (1.0 + 0.35 * record.access_count)
        freshness = math.exp(-age_days / max(1.0, half_life))
        return round(max(0.05, min(1.0, freshness)), 4)

    def get_memory(self, user_id: str, memory_id: str) -> MemoryDNA | None:
        doc = self._store.find_one(self.COLLECTION, {"user_id": user_id, "memory_id": memory_id})
        if not doc:
            return None
        return MemoryDNA.model_validate(doc)

    def list_memories(
        self,
        user_id: str,
        include_inactive: bool = False,
        memory_type: MemoryType | None = None,
        storage_tier: StorageTier | None = None,
        limit: int = 200,
    ) -> list[MemoryDNA]:
        filt: dict = {"user_id": user_id}
        if not include_inactive:
            filt["status"] = MemoryStatus.ACTIVE.value
        else:
            filt["status"] = {"$ne": MemoryStatus.DELETED.value}
        if memory_type:
            filt["memory_type"] = memory_type.value
        if storage_tier:
            filt["storage_tier"] = storage_tier.value

        rows = self._store.find_many(self.COLLECTION, filt, sort=[("updated_at", -1)], limit=limit)
        records = [MemoryDNA.model_validate(r) for r in rows]
        now = utc_now()
        for rec in records:
            rec.freshness_score = self.compute_freshness(rec, now)
        return records

    def ingest_candidate(
        self,
        candidate: MemoryDNA,
        force_supersede_similar: bool = False,
        idempotency_key: str | None = None,
    ) -> MemoryMutation:
        """Apply intelligent ADD/UPDATE/MERGE/SUPERSEDE/IGNORE decision on a candidate memory."""
        if idempotency_key:
            existing_idem = self._store.find_one(
                self.COLLECTION,
                {"user_id": candidate.user_id, "metadata.idempotency_key": idempotency_key},
            )
            if existing_idem:
                return MemoryMutation(
                    action=LifecycleAction.IGNORE,
                    memory_id=existing_idem["memory_id"],
                    reason="Idempotent duplicate write skipped.",
                )
            candidate.metadata["idempotency_key"] = idempotency_key

        if not candidate.embedding:
            candidate.embedding = self._embedder.embed(candidate.content)
            candidate.embedding_model_version = self._embedder.model_version

        # Match structured facts independently of vector similarity.
        key = fact_key(candidate)
        if key:
            peers = [(m, fact_key(m)) for m in self.list_memories(candidate.user_id, limit=10000)
                     if m.access_scope == candidate.access_scope and
                     (m.access_scope.value != "session" or m.session_id == candidate.session_id)]
            peers = [(m, k) for m, k in peers if k and k[0] == key[0]]
            for existing, old_key in peers:
                if normalize(old_key[1]) == normalize(key[1]):
                    self._store.update_one(self.COLLECTION, {"user_id": candidate.user_id, "memory_id": existing.memory_id},
                        {"$set": {"source_references": sorted(set(existing.source_references + candidate.source_references)), "updated_at": utc_now()},
                         "$inc": {"access_count": 1, "version": 1}})
                    return MemoryMutation(action=LifecycleAction.MERGE, memory_id=existing.memory_id, reason="Same normalized structured fact.")
            if peers and (candidate.metadata.get("explicit_change") or key[0] in {"name", "employee_id"}):
                candidate.superseded_memory_ids = [m.memory_id for m, _ in peers]
                candidate.version = max(m.version for m, _ in peers) + 1
                self._persist_new_memory(candidate)
                for existing, _ in peers:
                    self._store.update_one(self.COLLECTION, {"user_id": candidate.user_id, "memory_id": existing.memory_id},
                        {"$set": {"status": MemoryStatus.SUPERSEDED.value, "valid_to": candidate.valid_from,
                                  "superseded_by_id": candidate.memory_id, "updated_at": utc_now()}})
                    self._vectors.remove([existing.memory_id])
                self._audit.log(candidate.user_id, "memory_supersede", "memory", candidate.memory_id,
                                details={"superseded_ids": candidate.superseded_memory_ids})
                return MemoryMutation(action=LifecycleAction.SUPERSEDE, memory_id=candidate.memory_id,
                    target_memory_id=peers[0][0].memory_id, reason="Explicit structured fact change; prior facts preserved.")
            self._persist_new_memory(candidate)
            return MemoryMutation(action=LifecycleAction.ADD, memory_id=candidate.memory_id, reason="Added structured fact.")
        # Search existing active memories for semantic duplicates or conflicts
        neighbors = self._vectors.search(candidate.embedding, candidate.user_id, top_k=5)
        for mem_id, sim in neighbors:
            existing = self.get_memory(candidate.user_id, mem_id)
            if not existing or existing.status != MemoryStatus.ACTIVE or fact_key(existing):
                continue
            # Never let sibling memories extracted from the exact same turn supersede each other
            same_source_turn = bool(
                set(existing.source_references) & set(candidate.source_references)
            )

            # Exact or near-duplicate -> MERGE / reinforce
            if not same_source_turn and sim >= settings.duplicate_similarity_threshold and existing.memory_type == candidate.memory_type:
                merged_sources = sorted(set(existing.source_references + candidate.source_references))
                merged_entities = sorted(set(existing.related_entities + candidate.related_entities))
                new_conf = min(1.0, round(max(existing.confidence_score, candidate.confidence_score) + 0.03, 3))
                self._store.update_one(
                    self.COLLECTION,
                    {"user_id": candidate.user_id, "memory_id": existing.memory_id},
                    {
                        "$set": {
                            "source_references": merged_sources,
                            "related_entities": merged_entities,
                            "confidence_score": new_conf,
                            "freshness_score": 1.0,
                            "updated_at": utc_now(),
                        },
                        "$inc": {"access_count": 1, "version": 1},
                    },
                )
                self._audit.log(
                    user_id=candidate.user_id,
                    action="memory_merge",
                    resource_type="memory",
                    resource_id=existing.memory_id,
                    details={"similarity": round(sim, 3)},
                )
                return MemoryMutation(
                    action=LifecycleAction.MERGE,
                    memory_id=existing.memory_id,
                    reason=f"Merged near-duplicate memory (similarity={sim:.2f}).",
                    similarity=round(sim, 3),
                )

            # Supersession when explicit correction or high-overlap exclusive topic conflict
            if not same_source_turn and (
                (force_supersede_similar and sim >= 0.45 and existing.category == candidate.category)
                or self._is_conflicting_fact(existing, candidate, sim)
            ):
                now = utc_now()
                candidate.superseded_memory_ids = [existing.memory_id]
                candidate.version = existing.version + 1
                self._persist_new_memory(candidate)
                self._store.update_one(
                    self.COLLECTION,
                    {"user_id": candidate.user_id, "memory_id": existing.memory_id},
                    {
                        "$set": {
                            "status": MemoryStatus.SUPERSEDED.value,
                            "valid_to": now,
                            "superseded_by_id": candidate.memory_id,
                            "updated_at": now,
                        }
                    },
                )
                self._vectors.remove([existing.memory_id])
                self._audit.log(
                    user_id=candidate.user_id,
                    action="memory_supersede",
                    resource_type="memory",
                    resource_id=candidate.memory_id,
                    details={"superseded_id": existing.memory_id},
                )
                return MemoryMutation(
                    action=LifecycleAction.SUPERSEDE,
                    memory_id=candidate.memory_id,
                    target_memory_id=existing.memory_id,
                    reason="Superseded conflicting/outdated memory while preserving historical record.",
                    similarity=round(sim, 3),
                )

        # Otherwise ADD new memory
        self._persist_new_memory(candidate)
        self._audit.log(
            user_id=candidate.user_id,
            action="memory_add",
            resource_type="memory",
            resource_id=candidate.memory_id,
            details={"type": candidate.memory_type.value, "tier": candidate.storage_tier.value},
        )
        return MemoryMutation(
            action=LifecycleAction.ADD,
            memory_id=candidate.memory_id,
            reason=f"Added new {candidate.memory_type.value} memory to {candidate.storage_tier.value}.",
        )

    def _persist_new_memory(self, record: MemoryDNA) -> None:
        self._store.insert_one(self.COLLECTION, record.model_dump(mode="json"))
        self._vectors.upsert(record.memory_id, record.user_id, record.embedding)
        self._kg.ingest_memory(record)

    @staticmethod
    def _is_conflicting_fact(existing: MemoryDNA, candidate: MemoryDNA, sim: float) -> bool:
        if existing.content.strip().lower() == candidate.content.strip().lower():
            return False
        if sim < 0.40:
            return False
        conflict_markers = (
            ("role", "work as", "working as"),
            ("live in", "lives in", "city"),
            ("backend", "stack", "uses", "database"),
        )
        el = existing.content.lower()
        cl = candidate.content.lower()
        for group in conflict_markers:
            if any(g in el for g in group) and any(g in cl for g in group):
                return True
        return False

    def reinforce_memories(self, user_id: str, memory_ids: list[str]) -> None:
        """Increment access count and refresh retention on successfully used memories."""
        now = utc_now()
        for mid in memory_ids:
            self._store.update_one(
                self.COLLECTION,
                {"user_id": user_id, "memory_id": mid},
                {
                    "$inc": {"access_count": 1},
                    "$set": {"last_accessed_at": now, "freshness_score": 1.0},
                },
            )

    def update_memory(self, user_id: str, memory_id: str, updates: dict) -> MemoryDNA | None:
        existing = self.get_memory(user_id, memory_id)
        if not existing:
            return None
        patch = {k: v for k, v in updates.items() if v is not None}
        if not patch:
            return existing
        patch["updated_at"] = utc_now()
        if "content" in patch:
            new_emb = self._embedder.embed(patch["content"])
            patch["embedding"] = new_emb
            patch["embedding_model_version"] = self._embedder.model_version
            self._vectors.upsert(memory_id, user_id, new_emb)
        self._store.update_one(
            self.COLLECTION,
            {"user_id": user_id, "memory_id": memory_id},
            {"$set": patch, "$inc": {"version": 1}},
        )
        self._audit.log(user_id=user_id, action="memory_update", resource_type="memory", resource_id=memory_id)
        return self.get_memory(user_id, memory_id)

    def delete_memory(self, user_id: str, memory_id: str, hard_delete: bool = True) -> dict[str, int]:
        """Explicit deletion removing primary record, FAISS vector, KG edges, and derived records."""
        to_delete = [memory_id]
        # Find derived memories linked via derived_from_ids
        derived = self._store.find_many(
            self.COLLECTION,
            {"user_id": user_id, "derived_from_ids": memory_id},
        )
        for d in derived:
            to_delete.append(d["memory_id"])

        vec_removed = self._vectors.remove(to_delete)
        kg_removed = self._kg.delete_memories_from_graph(user_id, to_delete)
        if hard_delete:
            doc_removed = self._store.delete_many(
                self.COLLECTION,
                {"user_id": user_id, "memory_id": {"$in": to_delete}},
            )
        else:
            doc_removed = 0
            for mid in to_delete:
                if self._store.update_one(
                    self.COLLECTION,
                    {"user_id": user_id, "memory_id": mid},
                    {"$set": {"status": MemoryStatus.DELETED.value, "updated_at": utc_now()}},
                ):
                    doc_removed += 1

        self._audit.log(
            user_id=user_id,
            action="memory_delete",
            resource_type="memory",
            resource_id=memory_id,
            details={"cascade_ids": to_delete, "vectors_removed": vec_removed, "kg_edges_removed": kg_removed},
        )
        return {
            "memories_removed": doc_removed,
            "vectors_removed": vec_removed,
            "kg_edges_removed": kg_removed,
        }

    def run_maintenance(self, user_id: str) -> dict[str, int]:
        """Expire temporary/ephemeral memories, archive stale unpinned memories, and consolidate L2 -> L4."""
        now = utc_now()
        memories = self.list_memories(user_id, include_inactive=False, limit=1000)
        expired_count = 0
        archived_count = 0
        consolidated_count = 0

        l2_episodic_cluster: list[MemoryDNA] = []
        for mem in memories:
            # Never auto-delete or expire user-pinned memories solely on low usage
            if mem.pinned:
                continue

            if mem.expires_at is not None:
                exp = mem.expires_at.replace(tzinfo=timezone.utc) if mem.expires_at.tzinfo is None else mem.expires_at
                if exp <= now:
                    self._store.update_one(
                        self.COLLECTION,
                        {"user_id": user_id, "memory_id": mem.memory_id},
                        {"$set": {"status": MemoryStatus.EXPIRED.value, "updated_at": now}},
                    )
                    self._vectors.remove([mem.memory_id])
                    expired_count += 1
                    continue

            freshness = self.compute_freshness(mem, now)
            if freshness < 0.25 and mem.retention_policy != RetentionPolicy.PERMANENT and mem.access_count == 0:
                self._store.update_one(
                    self.COLLECTION,
                    {"user_id": user_id, "memory_id": mem.memory_id},
                    {
                        "$set": {
                            "status": MemoryStatus.ARCHIVED.value,
                            "retention_policy": RetentionPolicy.ARCHIVED.value,
                            "updated_at": now,
                        }
                    },
                )
                self._vectors.remove([mem.memory_id])
                archived_count += 1
                continue

            if mem.memory_type == MemoryType.EPISODIC and mem.storage_tier == StorageTier.L2:
                l2_episodic_cluster.append(mem)

        # Consolidate >= 3 L2 episodic memories into an L4 summary
        if len(l2_episodic_cluster) >= 3:
            batch = l2_episodic_cluster[:5]
            summary_lines = "; ".join(m.content.rstrip(".") for m in batch)
            consolidated = MemoryDNA(
                user_id=user_id,
                session_id=batch[0].session_id,
                content=f"Consolidated episodic summary: {summary_lines}.",
                memory_type=MemoryType.EPISODIC,
                category="consolidated_summary",
                storage_tier=StorageTier.L4,
                retention_policy=RetentionPolicy.PERMANENT,
                importance_score=0.82,
                confidence_score=0.88,
                freshness_score=1.0,
                derived_from_ids=[m.memory_id for m in batch],
                related_entities=sorted({e for m in batch for e in m.related_entities}),
                keywords=sorted({k for m in batch for k in m.keywords})[:20],
                embedding=self._embedder.embed(summary_lines),
                embedding_model_version=self._embedder.model_version,
                origin_kind="consolidated",
            )
            self._persist_new_memory(consolidated)
            for m in batch:
                self._store.update_one(
                    self.COLLECTION,
                    {"user_id": user_id, "memory_id": m.memory_id},
                    {"$set": {"storage_tier": StorageTier.L3.value, "updated_at": now}},
                )
            consolidated_count += 1

        self._audit.log(
            user_id=user_id,
            action="lifecycle_maintenance",
            resource_type="memory_vault",
            details={
                "expired": expired_count,
                "archived": archived_count,
                "consolidated": consolidated_count,
            },
        )
        return {
            "expired": expired_count,
            "archived": archived_count,
            "consolidated": consolidated_count,
        }
