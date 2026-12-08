"""Temporal Knowledge Graph engine with entity resolution, contradiction detection, and supersession."""

from __future__ import annotations

import re
from datetime import datetime

import networkx as nx

from backend.engine.facts import fact_key, content_tokens
from backend.ml.ner import EntityExtractor
from backend.schemas.graph import ContradictionRecord, GraphResponse, KGEntity, KGRelation
from backend.schemas.memory import MemoryDNA, utc_now
from backend.storage.graph_store import TemporalGraphStore

# Predicates that are mutually exclusive at any single point in time for a given subject
_EXCLUSIVE_PREDICATES = {
    "CURRENT_ROLE",
    "WORKS_AS",
    "LIVES_IN",
    "PRIMARY_STACK",
    "CURRENT_STATUS",
    "EMPLOYED_AT",
}


class TemporalKnowledgeGraph:
    """Extracts triples, resolves aliases, detects contradictions, and traverses multi-hop subgraphs."""

    def __init__(self, graph_store: TemporalGraphStore, ner: EntityExtractor) -> None:
        self._store = graph_store
        self._ner = ner

    def _resolve_or_create_entity(
        self,
        user_id: str,
        name: str,
        entity_type: str,
        memory_id: str,
    ) -> KGEntity:
        norm = name.strip().lower()
        existing = self._store.list_entities(user_id)
        for ent in existing:
            if ent.canonical_name.lower() == norm or norm in [a.lower() for a in ent.aliases]:
                ent.aliases = sorted(set(ent.aliases + [name.strip()]))
                ent.source_memory_ids = sorted(set(ent.source_memory_ids + [memory_id]))
                return self._store.upsert_entity(ent)

        entity = KGEntity(
            user_id=user_id,
            canonical_name=name.strip(),
            entity_type=entity_type,
            aliases=[name.strip()],
            source_memory_ids=[memory_id],
        )
        return self._store.upsert_entity(entity)

    def ingest_memory(self, memory: MemoryDNA) -> list[KGRelation]:
        """Extract subject-predicate-object triples and apply bi-temporal contradiction handling."""
        key = fact_key(memory)
        if key:
            pred, obj_type = {"name": ("HAS_NAME", "PERSON"), "employer": ("EMPLOYED_AT", "ORG"),
                "role": ("CURRENT_ROLE", "ROLE"), "location": ("LIVES_IN", "LOCATION"),
                "employee_id": ("HAS_EMPLOYEE_ID", "IDENTIFIER")}[key[0]]
            triples = [("User", "PERSON", pred, key[1], obj_type)]
        else:
            triples = self._extract_triples(memory.content)
        if not triples:
            # Ensure standalone entities are still registered for graph-assisted retrieval
            for ent_meta in self._ner.extract(memory.content):
                self._resolve_or_create_entity(
                    user_id=memory.user_id,
                    name=ent_meta["name"],
                    entity_type=ent_meta["type"],
                    memory_id=memory.memory_id,
                )
            return []

        created_relations: list[KGRelation] = []
        existing_rels = self._store.list_relations(memory.user_id, include_historical=False)

        for subj_name, subj_type, pred, obj_name, obj_type in triples:
            subj = self._resolve_or_create_entity(memory.user_id, subj_name, subj_type, memory.memory_id)
            obj = self._resolve_or_create_entity(memory.user_id, obj_name, obj_type, memory.memory_id)

            new_rel = KGRelation(
                user_id=memory.user_id,
                subject_id=subj.entity_id,
                subject_name=subj.canonical_name,
                predicate=pred,
                object_id=obj.entity_id,
                object_name=obj.canonical_name,
                fact_text=f"{subj.canonical_name} {pred.lower().replace('_', ' ')} {obj.canonical_name}",
                confidence=memory.confidence_score,
                source_memory_id=memory.memory_id,
                valid_from=memory.valid_from,
                is_current=True,
            )

            # Check for contradictory active relations on exclusive predicates
            if pred in _EXCLUSIVE_PREDICATES and (not key or memory.superseded_memory_ids):
                for old_rel in existing_rels:
                    if (
                        old_rel.is_current
                        and old_rel.subject_id == subj.entity_id
                        and old_rel.predicate == pred
                        and old_rel.object_name.lower() != obj.canonical_name.lower()
                    ):
                        self._store.supersede_relation(
                            user_id=memory.user_id,
                            old_relation_id=old_rel.relation_id,
                            new_relation_id=new_rel.relation_id,
                            closed_at=utc_now(),
                        )
                        self._store.record_contradiction(
                            ContradictionRecord(
                                user_id=memory.user_id,
                                subject_name=subj.canonical_name,
                                predicate=pred,
                                old_relation_id=old_rel.relation_id,
                                old_fact_text=old_rel.fact_text,
                                new_relation_id=new_rel.relation_id,
                                new_fact_text=new_rel.fact_text,
                                resolution_status="superseded",
                            )
                        )

            self._store.add_relation(new_rel)
            created_relations.append(new_rel)

        return created_relations

    @staticmethod
    def _extract_triples(text: str) -> list[tuple[str, str, str, str, str]]:
        """Deterministic pattern-based SPO extraction preserving temporal accuracy."""
        triples: list[tuple[str, str, str, str, str]] = []
        clean = text.strip()

        # Role / Employment patterns
        m = re.search(
            r"\b(?:i am working as|i work as|my current role is|i became|switched to working as)\s+(?:an?\s+)?([a-zA-Z0-9\s\-]{2,40}?)(?=\s+(?:but|and|at|in)|[.,;!?]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if m:
            triples.append(("User", "PERSON", "CURRENT_ROLE", m.group(1).strip(), "ROLE"))

        # Previous role pattern
        m_prev = re.search(
            r"\b(?:i previously worked as|my previous role was|used to work as|switched from)\s+(?:an?\s+)?([a-zA-Z0-9\s\-]{2,40}?)(?=\s+(?:to|but|and|at)|[.,;!?]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if m_prev:
            triples.append(("User", "PERSON", "PREVIOUS_ROLE", m_prev.group(1).strip(), "ROLE"))

        # Goal patterns
        m_goal = re.search(
            r"\b(?:my goal is to become|goal is to become|want to become|wants to focus on|want to focus on|want to learn)\s+(?:an?\s+)?([a-zA-Z0-9\s\+\#\.\-]{2,40}?)(?=[.,;!?]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if m_goal:
            triples.append(("User", "PERSON", "HAS_GOAL", m_goal.group(1).strip(), "GOAL"))

        # Location patterns
        m_loc = re.search(
            r"\b(?:i live in|moved to|based in|living in)\s+([A-Z][a-zA-Z\s\-]{1,35}?)(?=[.,;!?]|$)",
            clean,
        )
        if m_loc:
            triples.append(("User", "PERSON", "LIVES_IN", m_loc.group(1).strip(), "LOCATION"))

        # Primary stack / backend tool patterns
        m_stack = re.search(
            r"\b(?:switched\s+(?:primary\s+backend\s+stack\s+)?(?:from\s+[a-zA-Z0-9\/\s]+\s+)?to|primary stack is|backend uses|uses)\s+([a-zA-Z0-9\+\#\.\-\/]{2,35}?)(?=\s+(?:not|instead)|[.,;!?]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if m_stack:
            subj = "AgentMind" if "agentmind" in clean.lower() else "User"
            subj_type = "PROJECT" if subj == "AgentMind" else "PERSON"
            triples.append((subj, subj_type, "PRIMARY_STACK", m_stack.group(1).strip(), "TECH"))

        # Preference patterns
        m_pref = re.search(
            r"\b(?:i prefer|user prefers|prefer)\s+([a-zA-Z0-9\s\-]{3,45}?)(?=[.,;!?]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if m_pref:
            triples.append(("User", "PERSON", "PREFERS", m_pref.group(1).strip(), "PREFERENCE"))

        # Completed / event pattern
        m_comp = re.search(
            r"\b(?:i completed|completed|finished)\s+(?:my\s+)?([a-zA-Z0-9\s\-]{3,40}?)(?:\s+yesterday|[.,;!?]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if m_comp:
            triples.append(("User", "PERSON", "COMPLETED", m_comp.group(1).strip(), "PROJECT"))

        return triples

    def query_subgraph(
        self,
        user_id: str,
        query_entities: list[str],
        include_historical: bool = True,
        max_hops: int = 2,
    ) -> tuple[list[KGRelation], list[str]]:
        """Retrieve relevant relations & memory IDs via multi-hop NetworkX traversal."""
        entities = self._store.list_entities(user_id)
        rels = self._store.list_relations(user_id, include_historical=include_historical)
        if not entities and not rels:
            return [], []

        g = self._store.get_graph(user_id)
        seed_ids: set[str] = set()
        query_lower = {q.lower() for q in query_entities}
        for ent in entities:
            names = {ent.canonical_name.lower()} | {a.lower() for a in ent.aliases}
            if names & query_lower or any(len(q) >= 3 and q in content_tokens(ent.canonical_name) for q in query_lower):
                seed_ids.add(ent.entity_id)


        reachable_nodes: set[str] = set(seed_ids)
        undirected = g.to_undirected()
        for sid in seed_ids:
            if sid in undirected:
                lengths = nx.single_source_shortest_path_length(undirected, sid, cutoff=max_hops)
                reachable_nodes.update(lengths.keys())

        matched_rels: list[KGRelation] = []
        matched_mem_ids: list[str] = []
        for rel in rels:
            if not include_historical and rel.predicate == "PREVIOUS_ROLE":
                continue
            if rel.subject_id in reachable_nodes or rel.object_id in reachable_nodes:
                matched_rels.append(rel)
                if rel.source_memory_id not in matched_mem_ids:
                    matched_mem_ids.append(rel.source_memory_id)

        return matched_rels, matched_mem_ids

    def get_full_graph(self, user_id: str, include_historical: bool = True) -> GraphResponse:
        return GraphResponse(
            entities=self._store.list_entities(user_id),
            relations=self._store.list_relations(user_id, include_historical=include_historical),
            contradictions=self._store.list_contradictions(user_id),
        )

    def delete_memories_from_graph(self, user_id: str, memory_ids: list[str]) -> int:
        return self._store.delete_by_memory_ids(user_id, memory_ids)
