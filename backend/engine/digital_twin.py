"""Digital Twin profile builder & predictive context retriever."""

from __future__ import annotations

from backend.engine.lifecycle import MemoryLifecycleManager
from backend.engine.temporal_kg import TemporalKnowledgeGraph
from backend.schemas.cognitive import DigitalTwinProfile
from backend.schemas.memory import MemoryType, utc_now
from backend.storage.document_store import DocumentStore


class DigitalTwinManager:
    """Maintains an editable user Digital Twin and anticipates relevant context without fabricating facts."""

    COLLECTION = "digital_twins"

    def __init__(
        self,
        doc_store: DocumentStore,
        lifecycle: MemoryLifecycleManager,
        kg: TemporalKnowledgeGraph,
    ) -> None:
        self._store = doc_store
        self._lifecycle = lifecycle
        self._kg = kg

    def get_or_build(self, user_id: str) -> DigitalTwinProfile:
        """Synthesize fresh Digital Twin state from verified memories & Temporal KG, preserving manual notes."""
        existing = self._store.find_one(self.COLLECTION, {"user_id": user_id})
        custom_notes = existing.get("custom_notes", "") if existing else ""
        display_name = existing.get("display_name", "User") if existing else "User"

        memories = self._lifecycle.list_memories(user_id, include_inactive=False, limit=500)
        relations = self._kg._store.list_relations(user_id, include_historical=True)

        preferences: list[str] = []
        goals: list[str] = []
        skills: list[str] = []
        projects: list[str] = []
        decisions: list[str] = []
        inferred: list[str] = []
        entity_freq: dict[str, int] = {}

        for mem in memories:
            for ent in mem.related_entities:
                entity_freq[ent] = entity_freq.get(ent, 0) + 1

            is_confirmed = mem.confidence_score >= 0.75
            if mem.memory_type == MemoryType.PROFILE:
                if mem.category == "goal":
                    (goals if is_confirmed else inferred).append(mem.content)
                else:
                    (preferences if is_confirmed else inferred).append(mem.content)
            elif mem.memory_type == MemoryType.PROCEDURAL:
                skills.append(mem.content)
            elif mem.memory_type == MemoryType.WORKING:
                projects.append(mem.content)
            elif mem.memory_type == MemoryType.SEMANTIC:
                if any(w in mem.content.lower() for w in ("decided", "chose", "uses", "switched", "stack")):
                    decisions.append(mem.content)
                elif not is_confirmed:
                    inferred.append(mem.content)

        current_role = None
        historical_roles: list[str] = []
        for rel in relations:
            if rel.predicate in {"CURRENT_ROLE", "WORKS_AS"}:
                if rel.is_current and not current_role:
                    current_role = rel.object_name
                elif not rel.is_current and rel.object_name not in historical_roles:
                    historical_roles.append(rel.object_name)
            elif rel.predicate == "PREVIOUS_ROLE" and rel.object_name not in historical_roles:
                historical_roles.append(rel.object_name)
            elif rel.predicate == "HAS_GOAL" and rel.is_current:
                if rel.fact_text not in goals:
                    goals.append(rel.fact_text)
            elif rel.predicate == "PREFERS" and rel.is_current:
                if rel.fact_text not in preferences:
                    preferences.append(rel.fact_text)

        top_topics = [k for k, _ in sorted(entity_freq.items(), key=lambda x: x[1], reverse=True)[:6]]

        twin = DigitalTwinProfile(
            user_id=user_id,
            display_name=display_name,
            confirmed_preferences=list(dict.fromkeys(preferences))[:12],
            confirmed_goals=list(dict.fromkeys(goals))[:12],
            confirmed_skills=list(dict.fromkeys(skills))[:12],
            active_projects=list(dict.fromkeys(projects))[:10],
            key_decisions=list(dict.fromkeys(decisions))[:10],
            historical_roles=historical_roles[:10],
            current_role=current_role,
            inferred_interests=list(dict.fromkeys(inferred))[:10],
            predictive_focus_topics=top_topics,
            custom_notes=custom_notes,
            updated_at=utc_now(),
        )
        self._store.update_one(
            self.COLLECTION,
            {"user_id": user_id},
            {"$set": twin.model_dump(mode="json")},
            upsert=True,
        )
        return twin

    def update_manual_fields(self, user_id: str, display_name: str | None = None, custom_notes: str | None = None) -> DigitalTwinProfile:
        """Allow user to edit Digital Twin profile fields directly."""
        twin = self.get_or_build(user_id)
        patch: dict = {"updated_at": utc_now()}
        if display_name is not None:
            patch["display_name"] = display_name
        if custom_notes is not None:
            patch["custom_notes"] = custom_notes
        self._store.update_one(self.COLLECTION, {"user_id": user_id}, {"$set": patch}, upsert=True)
        return self.get_or_build(user_id)

    def predict_context_memory_ids(self, user_id: str, query: str) -> list[str]:
        """Anticipate relevant memory IDs from active tasks/projects/entities without treating predictions as facts."""
        memories = self._lifecycle.list_memories(user_id, include_inactive=False, limit=250)
        q_low = query.lower()

        # Find active working tasks & related entities
        active_entities: set[str] = set()
        for mem in memories:
            if mem.memory_type == MemoryType.WORKING or any(e.lower() in q_low for e in mem.related_entities):
                active_entities.update(e.lower() for e in mem.related_entities)

        if not active_entities:
            return []

        prefetched: list[tuple[str, float]] = []
        for mem in memories:
            if mem.memory_type in {MemoryType.PROCEDURAL, MemoryType.SEMANTIC, MemoryType.PROFILE}:
                overlap = len(active_entities & {e.lower() for e in mem.related_entities})
                if overlap > 0:
                    prefetched.append((mem.memory_id, overlap * mem.importance_score))
        prefetched.sort(key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in prefetched[:5]]

    @staticmethod
    def to_compact_summary(twin: DigitalTwinProfile) -> str:
        parts = []
        if twin.current_role:
            parts.append(f"Role={twin.current_role}")
        if twin.confirmed_goals:
            parts.append("Goals=" + "; ".join(twin.confirmed_goals[:2]))
        if twin.confirmed_preferences:
            parts.append("Prefs=" + "; ".join(twin.confirmed_preferences[:2]))
        if twin.predictive_focus_topics:
            parts.append("Focus=" + ", ".join(twin.predictive_focus_topics[:4]))
        return " | ".join(parts) or "No confirmed profile yet"
