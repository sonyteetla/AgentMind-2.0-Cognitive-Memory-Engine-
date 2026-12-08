"""Memory Health diagnostics and actionable maintenance recommendations."""

from __future__ import annotations

from datetime import timezone

import numpy as np

from backend.config import settings
from backend.engine.lifecycle import MemoryLifecycleManager
from backend.engine.temporal_kg import TemporalKnowledgeGraph
from backend.schemas.health import HealthRecommendation, MemoryHealthReport
from backend.schemas.memory import MemoryStatus, utc_now
from backend.storage.document_store import DocumentStore


class MemoryHealthMonitor:
    """Computes real-time measurable memory quality, latency, utilization, and maintenance insights."""

    def __init__(
        self,
        doc_store: DocumentStore,
        lifecycle: MemoryLifecycleManager,
        kg: TemporalKnowledgeGraph,
    ) -> None:
        self._store = doc_store
        self._lifecycle = lifecycle
        self._kg = kg

    def build_report(self, user_id: str) -> MemoryHealthReport:
        now = utc_now()
        all_rows = self._store.find_many("memories", {"user_id": user_id})
        active = self._lifecycle.list_memories(user_id, include_inactive=False, limit=5000)

        type_dist: dict[str, int] = {}
        tier_dist: dict[str, int] = {}
        ret_dist: dict[str, int] = {}
        conf_dist = {"high (>=0.85)": 0, "medium (0.65-0.85)": 0, "low (<0.65)": 0}

        stale_count = 0
        pinned_count = 0
        utilized_count = 0
        for mem in active:
            type_dist[mem.memory_type.value] = type_dist.get(mem.memory_type.value, 0) + 1
            tier_dist[mem.storage_tier.value] = tier_dist.get(mem.storage_tier.value, 0) + 1
            ret_dist[mem.retention_policy.value] = ret_dist.get(mem.retention_policy.value, 0) + 1
            if mem.confidence_score >= 0.85:
                conf_dist["high (>=0.85)"] += 1
            elif mem.confidence_score >= 0.65:
                conf_dist["medium (0.65-0.85)"] += 1
            else:
                conf_dist["low (<0.65)"] += 1
            if mem.pinned:
                pinned_count += 1
            if mem.access_count > 0:
                utilized_count += 1
            if self._lifecycle.compute_freshness(mem, now) < 0.4 and not mem.pinned:
                stale_count += 1

        expired_count = sum(1 for r in all_rows if r.get("status") == MemoryStatus.EXPIRED.value)
        superseded_count = sum(1 for r in all_rows if r.get("status") == MemoryStatus.SUPERSEDED.value)

        # Duplicate candidates among active memories (cosine >= threshold)
        dup_candidates = 0
        vecs = [np.asarray(m.embedding, dtype=np.float32) for m in active if m.embedding]
        if len(vecs) >= 2:
            mat = np.vstack(vecs)
            sims = mat @ mat.T
            n = sims.shape[0]
            for i in range(n):
                for j in range(i + 1, n):
                    if sims[i, j] >= settings.duplicate_similarity_threshold:
                        dup_candidates += 1

        contradictions = self._kg._store.list_contradictions(user_id)
        unresolved_contradictions = sum(1 for c in contradictions if c.resolution_status != "resolved" and c.resolution_status != "superseded")

        # Trace metrics: retrieval success rate, avg & p95 latency
        traces = self._store.find_many("decision_traces", {"user_id": user_id}, sort=[("created_at", -1)], limit=500)
        latencies = [float(t.get("total_duration_ms", 0.0)) for t in traces]
        retrieval_traces = [t for t in traces if t.get("routing_status") in {"SUCCESS", "NO_EVIDENCE"}]
        success_traces = [t for t in retrieval_traces if t.get("routing_status") == "SUCCESS"]
        retrieval_success_rate = round(len(success_traces) / len(retrieval_traces), 4) if retrieval_traces else 1.0
        avg_lat = round(float(np.mean(latencies)), 2) if latencies else 0.0
        p95_lat = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
        utilization = round(utilized_count / len(active), 4) if active else 0.0

        # Feedback outcomes
        replays = self._store.find_many("experience_replay", {"user_id": user_id})
        feedback_outcomes: dict[str, int] = {}
        for rp in replays:
            rating = rp.get("rating")
            if rating:
                feedback_outcomes[rating] = feedback_outcomes.get(rating, 0) + 1

        # Actionable recommendations
        recs: list[HealthRecommendation] = []
        if dup_candidates > 0:
            recs.append(
                HealthRecommendation(
                    recommendation_id="rec_dups",
                    severity="warning",
                    title="Merge near-duplicate memories",
                    description=f"Detected {dup_candidates} high-similarity active memory pair(s) that can be merged.",
                    action_key="merge_duplicates",
                    affected_count=dup_candidates,
                )
            )
        if stale_count > 0 or expired_count > 0:
            recs.append(
                HealthRecommendation(
                    recommendation_id="rec_maint",
                    severity="info",
                    title="Run adaptive decay & consolidation",
                    description=f"{stale_count} stale unpinned and {expired_count} expired records need lifecycle sweep.",
                    action_key="consolidate",
                    affected_count=stale_count + expired_count,
                )
            )
        if unresolved_contradictions > 0:
            recs.append(
                HealthRecommendation(
                    recommendation_id="rec_contra",
                    severity="critical",
                    title="Review unresolved knowledge contradictions",
                    description=f"{unresolved_contradictions} contradiction(s) require explicit verification.",
                    action_key="resolve_contradictions",
                    affected_count=unresolved_contradictions,
                )
            )
        l2_count = tier_dist.get("L2", 0)
        if l2_count >= 3:
            recs.append(
                HealthRecommendation(
                    recommendation_id="rec_l2",
                    severity="info",
                    title="Consolidate L2 episodic memories to L4",
                    description=f"{l2_count} short-term L2 episodes are ready for L4 summary consolidation.",
                    action_key="consolidate",
                    affected_count=l2_count,
                )
            )

        return MemoryHealthReport(
            user_id=user_id,
            storage_backend=self._store.backend_name,
            total_active_memories=len(active),
            total_memories_all_states=len(all_rows),
            memory_type_distribution=type_dist,
            storage_tier_distribution=tier_dist,
            retention_policy_distribution=ret_dist,
            duplicate_candidates=dup_candidates,
            unresolved_contradictions=unresolved_contradictions,
            superseded_facts_count=superseded_count,
            expired_memories=expired_count,
            stale_memories=stale_count,
            pinned_memories=pinned_count,
            confidence_distribution=conf_dist,
            retrieval_success_rate=retrieval_success_rate,
            avg_retrieval_latency_ms=avg_lat,
            p95_retrieval_latency_ms=p95_lat,
            memory_utilization_rate=utilization,
            feedback_outcomes=feedback_outcomes,
            recommendations=recs,
        )

    def merge_duplicates(self, user_id: str) -> dict[str, int]:
        """Merge active near-duplicate memory pairs (preserving pinned ones)."""
        active = self._lifecycle.list_memories(user_id, include_inactive=False, limit=1000)
        merged = 0
        removed_ids: set[str] = set()
        for i in range(len(active)):
            m1 = active[i]
            if m1.memory_id in removed_ids or not m1.embedding:
                continue
            for j in range(i + 1, len(active)):
                m2 = active[j]
                if m2.memory_id in removed_ids or not m2.embedding or m1.memory_type != m2.memory_type:
                    continue
                sim = self._lifecycle._embedder.cosine_similarity(m1.embedding, m2.embedding)
                if sim >= settings.duplicate_similarity_threshold:
                    keep, drop = (m2, m1) if (m2.pinned and not m1.pinned) else (m1, m2)
                    self._lifecycle.update_memory(
                        user_id,
                        keep.memory_id,
                        {"source_references": sorted(set(keep.source_references + drop.source_references))},
                    )
                    self._lifecycle.delete_memory(user_id, drop.memory_id, hard_delete=True)
                    removed_ids.add(drop.memory_id)
                    merged += 1
        return {"merged_pairs": merged}
