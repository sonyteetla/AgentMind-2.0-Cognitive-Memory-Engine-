"""Episodic segmentation and hierarchical topic index inspired by Nemori & ChatIndex."""

from __future__ import annotations

import re

from backend.schemas.cognitive import EpisodeRecord, TopicNode
from backend.schemas.memory import MemoryDNA, new_id, utc_now
from backend.storage.document_store import DocumentStore

_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Architecture & Backend": ("fastapi", "api", "backend", "mongodb", "database", "schema", "server", "python", "java", "flask"),
    "Knowledge Graph & NLP": ("graph", "entity", "ner", "spacy", "relation", "contradiction", "temporal", "embedding", "onnx"),
    "Career & Profile": ("role", "job", "career", "goal", "prefer", "preference", "learn", "focus", "live"),
    "Deployment & Ops": ("deploy", "deployment", "docker", "error", "bug", "failure", "test", "pytest", "ci"),
    "Workflow & Reflection": ("workflow", "reflection", "feedback", "lesson", "health", "benchmark"),
}


def infer_topic(text: str) -> str:
    """Assign a high-level topic label for hierarchical indexing."""
    lower = text.lower()
    best_topic = "General Context"
    best_hits = 0
    for topic, kws in _TOPIC_KEYWORDS.items():
        hits = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}\b", lower))
        if hits > best_hits:
            best_hits = hits
            best_topic = topic
    return best_topic


class EpisodicManager:
    """Segments turns into episodes, generates summaries, and maintains topic hierarchies."""

    COLLECTION = "episodes"

    def __init__(self, doc_store: DocumentStore) -> None:
        self._store = doc_store

    def record_turn_to_episode(
        self,
        user_id: str,
        session_id: str,
        turn_id: str,
        user_text: str,
        answer_text: str,
        memories_created: list[MemoryDNA],
        entities: list[str],
    ) -> EpisodeRecord:
        """Append turn to the active topic-matching episode or start a new segment."""
        topic = infer_topic(user_text + " " + " ".join(entities))
        latest = self._store.find_many(
            self.COLLECTION,
            {"user_id": user_id, "session_id": session_id},
            sort=[("ended_at", -1)],
            limit=1,
        )

        if latest and latest[0].get("topic") == topic and len(latest[0].get("turn_ids", [])) < 6:
            ep = EpisodeRecord.model_validate(latest[0])
            ep.turn_ids.append(turn_id)
            ep.memory_ids = sorted(set(ep.memory_ids + [m.memory_id for m in memories_created]))
            ep.entity_names = sorted(set(ep.entity_names + entities))
            ep.ended_at = utc_now()
            snippet = user_text.strip().rstrip(".")
            if snippet and snippet not in ep.summary:
                ep.summary = f"{ep.summary} | {snippet}"[:600]
            self._store.update_one(
                self.COLLECTION,
                {"user_id": user_id, "episode_id": ep.episode_id},
                {"$set": ep.model_dump(mode="json")},
            )
            return ep

        title_words = user_text.strip().split()[:7]
        title = " ".join(title_words) + ("..." if len(user_text.strip().split()) > 7 else "")
        ep = EpisodeRecord(
            episode_id=new_id("ep"),
            user_id=user_id,
            session_id=session_id,
            title=title or topic,
            topic=topic,
            summary=user_text.strip()[:300],
            turn_ids=[turn_id],
            memory_ids=[m.memory_id for m in memories_created],
            entity_names=sorted(set(entities)),
        )
        self._store.insert_one(self.COLLECTION, ep.model_dump(mode="json"))
        return ep

    def list_episodes(self, user_id: str, limit: int = 50) -> list[EpisodeRecord]:
        rows = self._store.find_many(
            self.COLLECTION,
            {"user_id": user_id},
            sort=[("ended_at", -1)],
            limit=limit,
        )
        return [EpisodeRecord.model_validate(r) for r in rows]

    def get_topic_hierarchy(self, user_id: str) -> list[TopicNode]:
        """Build hierarchical topic -> episode index."""
        episodes = self.list_episodes(user_id, limit=200)
        grouped: dict[str, list[EpisodeRecord]] = {}
        for ep in episodes:
            grouped.setdefault(ep.topic, []).append(ep)

        nodes: list[TopicNode] = []
        for topic, eps in grouped.items():
            nodes.append(
                TopicNode(
                    topic=topic,
                    episode_count=len(eps),
                    episode_ids=[e.episode_id for e in eps],
                    latest_summary=eps[0].summary,
                    last_updated=eps[0].ended_at,
                )
            )
        nodes.sort(key=lambda n: n.last_updated, reverse=True)
        return nodes
