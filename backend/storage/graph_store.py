"""NetworkX + DocumentStore persistent Temporal Knowledge Graph."""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any

import networkx as nx

from backend.schemas.graph import ContradictionRecord, KGEntity, KGRelation
from backend.schemas.memory import utc_now
from backend.storage.document_store import DocumentStore


class TemporalGraphStore:
    """Maintains entity nodes and bi-temporal relation edges backed by DocumentStore."""

    ENTITIES_COL = "kg_entities"
    EDGES_COL = "kg_edges"
    CONTRADICTIONS_COL = "kg_contradictions"

    def __init__(self, doc_store: DocumentStore) -> None:
        self._store = doc_store
        self._lock = threading.RLock()
        self._graphs: dict[str, nx.MultiDiGraph] = {}

    def _build_user_graph(self, user_id: str) -> nx.MultiDiGraph:
        g = nx.MultiDiGraph()
        for ent in self._store.find_many(self.ENTITIES_COL, {"user_id": user_id}):
            g.add_node(ent["entity_id"], **ent)
        for rel in self._store.find_many(self.EDGES_COL, {"user_id": user_id}):
            g.add_edge(rel["subject_id"], rel["object_id"], key=rel["relation_id"], **rel)
        self._graphs[user_id] = g
        return g

    def get_graph(self, user_id: str) -> nx.MultiDiGraph:
        with self._lock:
            if user_id not in self._graphs:
                return self._build_user_graph(user_id)
            return self._graphs[user_id]

    def upsert_entity(self, entity: KGEntity) -> KGEntity:
        with self._lock:
            existing = self._store.find_one(
                self.ENTITIES_COL,
                {"user_id": entity.user_id, "entity_id": entity.entity_id},
            )
            if existing:
                merged_aliases = sorted(set(existing.get("aliases", []) + entity.aliases))
                merged_sources = sorted(set(existing.get("source_memory_ids", []) + entity.source_memory_ids))
                self._store.update_one(
                    self.ENTITIES_COL,
                    {"user_id": entity.user_id, "entity_id": entity.entity_id},
                    {
                        "$set": {
                            "aliases": merged_aliases,
                            "source_memory_ids": merged_sources,
                            "last_seen": utc_now(),
                        },
                        "$inc": {"mention_count": 1},
                    },
                )
            else:
                self._store.insert_one(self.ENTITIES_COL, entity.model_dump(mode="json"))
            self._graphs.pop(entity.user_id, None)
            return entity

    def add_relation(self, relation: KGRelation) -> KGRelation:
        with self._lock:
            self._store.insert_one(self.EDGES_COL, relation.model_dump(mode="json"))
            self._graphs.pop(relation.user_id, None)
            return relation

    def supersede_relation(self, user_id: str, old_relation_id: str, new_relation_id: str, closed_at: datetime | None = None) -> None:
        now = closed_at or utc_now()
        with self._lock:
            self._store.update_one(
                self.EDGES_COL,
                {"user_id": user_id, "relation_id": old_relation_id},
                {
                    "$set": {
                        "valid_to": now,
                        "invalidated_at": now,
                        "superseded_by_id": new_relation_id,
                        "is_current": False,
                    }
                },
            )
            self._graphs.pop(user_id, None)

    def record_contradiction(self, contradiction: ContradictionRecord) -> None:
        with self._lock:
            self._store.insert_one(self.CONTRADICTIONS_COL, contradiction.model_dump(mode="json"))

    def list_entities(self, user_id: str) -> list[KGEntity]:
        rows = self._store.find_many(self.ENTITIES_COL, {"user_id": user_id})
        return [KGEntity.model_validate(r) for r in rows]

    def list_relations(self, user_id: str, include_historical: bool = True) -> list[KGRelation]:
        filt: dict[str, Any] = {"user_id": user_id}
        if not include_historical:
            filt["is_current"] = True
        rows = self._store.find_many(self.EDGES_COL, filt, sort=[("valid_from", -1)])
        return [KGRelation.model_validate(r) for r in rows]

    def list_contradictions(self, user_id: str) -> list[ContradictionRecord]:
        rows = self._store.find_many(self.CONTRADICTIONS_COL, {"user_id": user_id}, sort=[("detected_at", -1)])
        return [ContradictionRecord.model_validate(r) for r in rows]

    def resolve_contradiction_record(self, user_id: str, contradiction_id: str) -> bool:
        return self._store.update_one(
            self.CONTRADICTIONS_COL,
            {"user_id": user_id, "contradiction_id": contradiction_id},
            {"$set": {"resolution_status": "resolved"}},
        )

    def delete_by_memory_ids(self, user_id: str, memory_ids: list[str]) -> int:
        """Remove graph edges and unlink entities derived from deleted memories."""
        if not memory_ids:
            return 0
        with self._lock:
            deleted_edges = self._store.delete_many(
                self.EDGES_COL,
                {"user_id": user_id, "source_memory_id": {"$in": memory_ids}},
            )
            target_set = set(memory_ids)
            for ent in self._store.find_many(self.ENTITIES_COL, {"user_id": user_id}):
                remaining = [mid for mid in ent.get("source_memory_ids", []) if mid not in target_set]
                if not remaining:
                    self._store.delete_one(self.ENTITIES_COL, {"user_id": user_id, "entity_id": ent["entity_id"]})
                elif len(remaining) != len(ent.get("source_memory_ids", [])):
                    self._store.update_one(
                        self.ENTITIES_COL,
                        {"user_id": user_id, "entity_id": ent["entity_id"]},
                        {"$set": {"source_memory_ids": remaining}},
                    )
            self._graphs.pop(user_id, None)
            return deleted_edges
