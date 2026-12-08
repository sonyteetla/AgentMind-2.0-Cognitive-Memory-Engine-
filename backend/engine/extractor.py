"""Intelligent multi-memory extraction with NER and independent DNA scoring."""

from __future__ import annotations

import re
from datetime import timedelta

from backend.engine.facts import COMMAND, clauses, personal_fact, LABELS, is_question
from backend.engine.security import mask_sensitive_data, sanitize_text
from backend.ml.embeddings import EmbeddingEngine
from backend.ml.ner import EntityExtractor
from backend.schemas.memory import (
    AccessScope,
    MemoryDNA,
    MemoryType,
    RetentionPolicy,
    StorageTier,
    utc_now,
)

_QUESTION_PREFIXES = (
    "what ",
    "who ",
    "when ",
    "where ",
    "why ",
    "how ",
    "which ",
    "can you ",
    "could you ",
    "do you ",
    "tell me ",
    "summarize ",
    "list ",
    "show ",
)

_EPHEMERAL_NOISE = {"ok", "okay", "thanks", "thank you", "hi", "hello", "hey", "cool", "got it", "nice", "yes", "no"}


def extract_keywords(text: str) -> list[str]:
    """Extract normalized indexable keywords."""
    stop = {"the", "and", "for", "with", "that", "this", "from", "have", "want", "into", "about", "what", "your"}
    tokens = re.findall(r"[a-zA-Z0-9_\-]{2,}", text.lower())
    seen: list[str] = []
    for tok in tokens:
        if tok not in stop and tok not in seen:
            seen.append(tok)
    return seen[:20]


def compute_importance_score(content: str, mem_type: MemoryType, is_correction: bool = False, pinned: bool = False) -> float:
    """Compute importance independently from confidence and freshness."""
    score = 0.45
    if mem_type in {MemoryType.PROFILE, MemoryType.PROCEDURAL, MemoryType.REFLECTIVE}:
        score += 0.25
    elif mem_type == MemoryType.SEMANTIC:
        score += 0.20
    elif mem_type == MemoryType.WORKING:
        score += 0.10

    lower = content.lower()
    if any(k in lower for k in ("goal", "deadline", "prefer", "always", "never", "switched", "role", "project", "decision")):
        score += 0.15
    if is_correction:
        score += 0.18
    if pinned:
        score = max(score, 0.92)
    return round(min(1.0, score), 3)


def compute_confidence_score(origin_kind: str, explicit_statement: bool = True) -> float:
    """Compute epistemic confidence independently from importance."""
    base = {
        "user_correction": 0.96,
        "explicit_user": 0.92,
        "extracted": 0.84 if explicit_statement else 0.65,
        "reflection": 0.72,
        "consolidated": 0.86,
        "inferred": 0.58,
    }.get(origin_kind, 0.75)
    return round(base, 3)


class MemoryExtractor:
    """Extracts typed, schema-validated MemoryDNA candidates from user messages."""

    def __init__(self, embedder: EmbeddingEngine, ner: EntityExtractor) -> None:
        self._embedder = embedder
        self._ner = ner

    def should_skip_storage(self, text: str) -> bool:
        """Filter out trivial greetings and pure read-only queries."""
        stripped = text.strip().lower().rstrip("?!.")
        if len(stripped) < 4 or stripped in _EPHEMERAL_NOISE or COMMAND.fullmatch(text.strip()) or is_question(text):
            return True
        if text.strip().endswith("?") and not any(
            k in stripped for k in ("remember", "correction", "actually", "update my", "i switched", "i prefer")
        ):
            return True
        if stripped.startswith(_QUESTION_PREFIXES) and "remember" not in stripped:
            return True
        return False

    def extract_candidates(
        self,
        user_id: str,
        session_id: str,
        text: str,
        source_ref: str = "chat_turn",
        explicit_correction: bool = False,
    ) -> list[MemoryDNA]:
        """Extract one or more typed MemoryDNA records from an utterance."""
        sanitized, _ = sanitize_text(text)
        masked, _ = mask_sensitive_data(sanitized)
        if not masked or self.should_skip_storage(masked):
            return []

        parts = clauses(masked)
        candidates: list[MemoryDNA] = []
        for clause in parts:
            fact = personal_fact(clause)
            if fact:
                key, value = fact
                record = self._build_record(user_id, session_id, f"{LABELS[key]} {value}.",
                    MemoryType.SEMANTIC, key, StorageTier.L3, RetentionPolicy.REINFORCED,
                    source_ref, "explicit_user")
                record.metadata.update(subject="User", predicate=key, object=value,
                    explicit_change=bool(re.search(r"\b(?:actually|now|switched|correction)\b", clause, re.I)))
                candidates.append(record)
                continue
            if self.should_skip_storage(clause):
                continue
            if not re.match(r"^(?:i\b|my\b|we\b|user\b|remember that\b|note that\b|correction:|actually\b|from now on\b)", clause, re.I):
                continue
            extracted_list = self._classify_clause(
                user_id=user_id,
                session_id=session_id,
                clause=clause,
                source_ref=source_ref,
                explicit_correction=explicit_correction,
            )
            candidates.extend(extracted_list)
        return candidates

    @staticmethod
    def _split_clauses(text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?;])\s+|\s+\band\s+(?=from now on|i |my |currently|now|we )", text, flags=re.IGNORECASE)
        return [p.strip(" ,;") for p in parts if len(p.strip(" ,;")) >= 5]

    def _classify_clause(
        self,
        user_id: str,
        session_id: str,
        clause: str,
        source_ref: str,
        explicit_correction: bool,
    ) -> list[MemoryDNA]:
        lower = clause.lower()
        results: list[MemoryDNA] = []

        # Special multi-goal decomposition pattern: "focus on Python and AI" -> 2 profile goals
        focus_match = re.search(
            r"(?:want to|plan to|going to|aim to)\s+(?:focus on|learn|study|master)\s+([a-zA-Z0-9\+\#\.\-]+)\s+and\s+([a-zA-Z0-9\+\#\.\-]+)",
            clause,
            flags=re.IGNORECASE,
        )
        if focus_match:
            item_a = focus_match.group(1).strip(" .,!?;")
            item_b = focus_match.group(2).strip(" .,!?;")
            for target in (item_a, item_b):
                results.append(
                    self._build_record(
                        user_id=user_id,
                        session_id=session_id,
                        content=f"User wants to focus on {target}.",
                        mem_type=MemoryType.PROFILE,
                        category="goal",
                        tier=StorageTier.L3,
                        retention=RetentionPolicy.REINFORCED,
                        source_ref=source_ref,
                        origin_kind="extracted",
                    )
                )
            return results

        # Determine cognitive type, tier, category, and retention policy independently
        mem_type = MemoryType.SEMANTIC
        category = "fact"
        tier = StorageTier.L3
        retention = RetentionPolicy.REINFORCED
        scope = AccessScope.USER
        expires_at = None

        if any(k in lower for k in ("currently debugging", "right now", "this task", "current sprint", "today's task", "deadline")):
            mem_type = MemoryType.WORKING
            category = "task"
            tier = StorageTier.L1
            retention = RetentionPolicy.EPHEMERAL if "right now" in lower else RetentionPolicy.TEMPORARY
            scope = AccessScope.SESSION if "right now" in lower else AccessScope.USER
            expires_at = utc_now() + timedelta(days=7 if retention == RetentionPolicy.TEMPORARY else 1)
        elif any(k in lower for k in ("yesterday", "completed", "deployed", "failed", "happened", "attended", "finished", "last week")):
            mem_type = MemoryType.EPISODIC
            category = "event"
            tier = StorageTier.L2
            retention = RetentionPolicy.REINFORCED
        elif any(k in lower for k in ("steps to", "procedure", "how to", "checklist", "runbook", "workflow", "before deploying")):
            mem_type = MemoryType.PROCEDURAL
            category = "procedure"
            tier = StorageTier.L3
            retention = RetentionPolicy.PERMANENT
        elif any(k in lower for k in ("prefer", "prefers", "favorite", "dislike", "goal", "want to", "aspire", "become")):
            mem_type = MemoryType.PROFILE
            category = "goal" if any(g in lower for g in ("goal", "want to", "aspire", "become")) else "preference"
            tier = StorageTier.L3
            retention = RetentionPolicy.REINFORCED
        elif any(k in lower for k in ("lesson", "learned that", "next time", "mistake")):
            mem_type = MemoryType.REFLECTIVE
            category = "lesson"
            tier = StorageTier.L4
            retention = RetentionPolicy.PERMANENT
        elif any(k in lower for k in ("temporary", "for today", "only for now", "expires")):
            retention = RetentionPolicy.TEMPORARY
            tier = StorageTier.L2
            expires_at = utc_now() + timedelta(days=3)

        origin = "user_correction" if explicit_correction else "extracted"
        results.append(
            self._build_record(
                user_id=user_id,
                session_id=session_id,
                content=clause,
                mem_type=mem_type,
                category=category,
                tier=tier,
                retention=retention,
                scope=scope,
                source_ref=source_ref,
                origin_kind=origin,
                expires_at=expires_at,
                is_correction=explicit_correction,
            )
        )
        return results

    def _build_record(
        self,
        user_id: str,
        session_id: str,
        content: str,
        mem_type: MemoryType,
        category: str,
        tier: StorageTier,
        retention: RetentionPolicy,
        source_ref: str,
        origin_kind: str,
        scope: AccessScope = AccessScope.USER,
        expires_at=None,
        is_correction: bool = False,
    ) -> MemoryDNA:
        entities = [e["name"] for e in self._ner.extract(content)]
        return MemoryDNA(
            user_id=user_id,
            session_id=session_id,
            content=content,
            memory_type=mem_type,
            category=category,
            storage_tier=tier,
            retention_policy=retention,
            access_scope=scope,
            importance_score=compute_importance_score(content, mem_type, is_correction=is_correction),
            confidence_score=compute_confidence_score(origin_kind, explicit_statement=True),
            freshness_score=1.0,
            source_references=[source_ref],
            expires_at=expires_at,
            related_entities=entities,
            keywords=extract_keywords(content),
            embedding=self._embedder.embed(content),
            embedding_model_version=self._embedder.model_version,
            origin_kind=origin_kind,
        )
