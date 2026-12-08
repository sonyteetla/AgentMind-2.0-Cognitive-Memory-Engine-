"""Reflection Engine: experience replay, failure analysis, and evidence-backed learning."""

from __future__ import annotations

import re

from backend.engine.extractor import extract_keywords
from backend.engine.lifecycle import MemoryLifecycleManager
from backend.ml.embeddings import EmbeddingEngine
from backend.schemas.cognitive import FeedbackRequest, ReflectionLesson
from backend.schemas.memory import (
    MemoryDNA,
    MemoryType,
    RetentionPolicy,
    StorageTier,
    utc_now,
)
from backend.storage.document_store import DocumentStore


class ReflectionEngine:
    """Captures outcomes & user corrections, generates candidate lessons, and validates against evidence."""

    REPLAY_COL = "experience_replay"
    LESSONS_COL = "reflection_lessons"

    def __init__(
        self,
        doc_store: DocumentStore,
        lifecycle: MemoryLifecycleManager,
        embedder: EmbeddingEngine,
    ) -> None:
        self._store = doc_store
        self._lifecycle = lifecycle
        self._embedder = embedder

    def record_outcome(
        self,
        user_id: str,
        trace_id: str,
        query: str,
        routing_status: str,
        retrieved_ids: list[str],
        success: bool,
        failure_reason: str | None = None,
    ) -> None:
        """Persist an experience replay entry for successful or failed turns."""
        self._store.insert_one(
            self.REPLAY_COL,
            {
                "user_id": user_id,
                "trace_id": trace_id,
                "query": query,
                "routing_status": routing_status,
                "retrieved_ids": retrieved_ids,
                "success": success,
                "failure_reason": failure_reason,
                "timestamp": utc_now(),
            },
        )

    def process_feedback(self, feedback: FeedbackRequest) -> dict:
        """Capture user feedback, fix erroneous memories if flagged, and synthesize a lesson."""
        trace_doc = self._store.find_one(
            "decision_traces",
            {"user_id": feedback.user_id, "trace_id": feedback.trace_id},
        )
        retrieved_ids: list[str] = []
        raw_query = ""
        if trace_doc:
            raw_query = trace_doc.get("raw_query", "")
            retrieved_ids = trace_doc.get("evidence", {}).get("retrieved_memory_ids", [])

        self._store.insert_one(
            self.REPLAY_COL,
            {
                "user_id": feedback.user_id,
                "trace_id": feedback.trace_id,
                "query": raw_query,
                "rating": feedback.rating,
                "correction_text": feedback.correction_text,
                "target_memory_id": feedback.target_memory_id,
                "retrieved_ids": retrieved_ids,
                "success": feedback.rating == "helpful",
                "timestamp": utc_now(),
            },
        )

        # Positive feedback reinforces retrieved memories and supporting lessons
        if feedback.rating == "helpful":
            if retrieved_ids:
                self._lifecycle.reinforce_memories(feedback.user_id, retrieved_ids)
            return {"status": "reinforced", "reinforced_memories": retrieved_ids, "lesson": None}

        # Negative / correction feedback: update/supersede responsible memory & generate candidate lesson
        target_id = feedback.target_memory_id or (retrieved_ids[0] if retrieved_ids else None)
        if feedback.correction_text:
            correction_mem = MemoryDNA(
                user_id=feedback.user_id,
                session_id=feedback.session_id,
                content=feedback.correction_text.strip(),
                memory_type=MemoryType.SEMANTIC,
                category="correction",
                storage_tier=StorageTier.L3,
                retention_policy=RetentionPolicy.PERMANENT,
                importance_score=0.92,
                confidence_score=0.96,
                source_references=[f"feedback:{feedback.trace_id}"],
                evidence_references=[target_id] if target_id else [],
                keywords=extract_keywords(feedback.correction_text),
                embedding=self._embedder.embed(feedback.correction_text),
                embedding_model_version=self._embedder.model_version,
                origin_kind="user_correction",
            )
            self._lifecycle.ingest_candidate(correction_mem, force_supersede_similar=True)

        lesson = self._create_or_validate_lesson(
            user_id=feedback.user_id,
            trigger_type="user_correction" if feedback.correction_text else "retrieval_failure",
            source_trace_id=feedback.trace_id,
            problem_summary=f"Rating={feedback.rating} on query '{raw_query}'",
            candidate_lesson=(
                f"Prioritize verified correction '{feedback.correction_text}' when answering queries about "
                f"{', '.join(extract_keywords(raw_query or feedback.correction_text)[:4])}."
                if feedback.correction_text
                else f"Expand retrieval channels when answering '{raw_query}' (previous attempt lacked sufficient evidence)."
            ),
            evidence_ids=[i for i in ([target_id] + retrieved_ids) if i],
            keywords=extract_keywords((raw_query or "") + " " + (feedback.correction_text or "")),
            auto_validate=bool(feedback.correction_text),
        )
        return {"status": "corrected_and_reflected", "lesson": lesson.model_dump(mode="json")}

    def _create_or_validate_lesson(
        self,
        user_id: str,
        trigger_type: str,
        source_trace_id: str,
        problem_summary: str,
        candidate_lesson: str,
        evidence_ids: list[str],
        keywords: list[str],
        auto_validate: bool = False,
    ) -> ReflectionLesson:
        # Check if a similar candidate lesson already exists; if so, increment supporting evidence
        existing = self.list_lessons(user_id)
        kw_set = set(keywords)
        for les in existing:
            overlap = len(kw_set & set(les.retrieval_boost_keywords))
            if overlap >= 2 and les.trigger_type == trigger_type:
                new_support = les.supporting_count + 1
                new_status = "validated" if (new_support >= 2 or auto_validate) else les.status
                self._store.update_one(
                    self.LESSONS_COL,
                    {"user_id": user_id, "lesson_id": les.lesson_id},
                    {
                        "$set": {
                            "supporting_count": new_support,
                            "status": new_status,
                            "validated_at": utc_now() if new_status == "validated" else les.validated_at,
                            "evidence_memory_ids": sorted(set(les.evidence_memory_ids + evidence_ids)),
                        }
                    },
                )
                les.supporting_count = new_support
                les.status = new_status
                return les

        status = "validated" if (auto_validate and len(evidence_ids) >= 1) else "candidate"
        lesson = ReflectionLesson(
            user_id=user_id,
            trigger_type=trigger_type,
            source_trace_id=source_trace_id,
            problem_summary=problem_summary,
            candidate_lesson=candidate_lesson,
            evidence_memory_ids=list(dict.fromkeys(evidence_ids)),
            supporting_count=1,
            status=status,
            retrieval_boost_keywords=keywords[:8],
            validated_at=utc_now() if status == "validated" else None,
        )
        self._store.insert_one(self.LESSONS_COL, lesson.model_dump(mode="json"))

        # Persist validated lessons as Reflective memories in L4
        if status == "validated":
            ref_mem = MemoryDNA(
                user_id=user_id,
                session_id="reflection",
                content=candidate_lesson,
                memory_type=MemoryType.REFLECTIVE,
                category="lesson",
                storage_tier=StorageTier.L4,
                retention_policy=RetentionPolicy.PERMANENT,
                importance_score=0.85,
                confidence_score=0.82,
                evidence_references=lesson.evidence_memory_ids,
                keywords=lesson.retrieval_boost_keywords,
                embedding=self._embedder.embed(candidate_lesson),
                embedding_model_version=self._embedder.model_version,
                origin_kind="reflection",
            )
            self._lifecycle.ingest_candidate(ref_mem)

        return lesson

    def reflect_on_no_evidence(self, user_id: str, trace_id: str, query: str) -> ReflectionLesson:
        """Record retrieval gap as a candidate lesson without fabricating facts."""
        return self._create_or_validate_lesson(
            user_id=user_id,
            trigger_type="no_evidence",
            source_trace_id=trace_id,
            problem_summary=f"Insufficient supporting evidence for '{query}'",
            candidate_lesson=f"Prompt user or broaden entity/temporal aliases when queried about: {query}",
            evidence_ids=[],
            keywords=extract_keywords(query),
            auto_validate=False,
        )

    def validate_lesson(self, user_id: str, lesson_id: str, approve: bool = True) -> ReflectionLesson | None:
        doc = self._store.find_one(self.LESSONS_COL, {"user_id": user_id, "lesson_id": lesson_id})
        if not doc:
            return None
        new_status = "validated" if approve else "rejected"
        self._store.update_one(
            self.LESSONS_COL,
            {"user_id": user_id, "lesson_id": lesson_id},
            {"$set": {"status": new_status, "validated_at": utc_now() if approve else None}},
        )
        updated = self._store.find_one(self.LESSONS_COL, {"user_id": user_id, "lesson_id": lesson_id})
        return ReflectionLesson.model_validate(updated)

    def get_active_boost_keywords_and_lessons(self, user_id: str, query: str) -> tuple[list[str], list[str]]:
        """Return boost keywords and validated lesson texts relevant to query."""
        q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        validated = self._store.find_many(
            self.LESSONS_COL,
            {"user_id": user_id, "status": "validated"},
            sort=[("supporting_count", -1)],
            limit=30,
        )
        boost_kws: list[str] = []
        lesson_texts: list[str] = []
        for doc in validated:
            kws = [k.lower() for k in doc.get("retrieval_boost_keywords", [])]
            if q_tokens & set(kws):
                boost_kws.extend(kws)
                lesson_texts.append(doc["candidate_lesson"])
        return list(dict.fromkeys(boost_kws)), lesson_texts[:3]

    def list_lessons(self, user_id: str) -> list[ReflectionLesson]:
        rows = self._store.find_many(self.LESSONS_COL, {"user_id": user_id}, sort=[("created_at", -1)])
        return [ReflectionLesson.model_validate(r) for r in rows]

    def list_replay_history(self, user_id: str, limit: int = 50) -> list[dict]:
        return self._store.find_many(
            self.REPLAY_COL,
            {"user_id": user_id},
            sort=[("timestamp", -1)],
            limit=limit,
        )
