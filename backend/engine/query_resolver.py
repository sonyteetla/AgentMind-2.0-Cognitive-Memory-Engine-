"""Intelligent query resolution: validation, coreference, multi-intent, ambiguity & OOS routing."""

from __future__ import annotations

import re

from backend.config import settings
from backend.engine.facts import COMMAND, clauses, personal_fact, is_question
from backend.engine.security import sanitize_text
from backend.ml.classifier import IntentClassifier
from backend.ml.ner import EntityExtractor
from backend.schemas.memory import MemoryDNA
from backend.schemas.query import QueryResolution, RoutingStatus

_PRONOUN_PATTERN = re.compile(r"\b(it|that|this|they|them|those)\b", re.IGNORECASE)
_VAGUE_STANDALONE = {"help", "fix it", "do that", "check it", "update it", "tell me", "what about it", "explain"}


class QueryResolver:
    """Resolves pronouns, decomposes multi-intents, and assigns calibrated/honest routing statuses."""

    def __init__(self, classifier: IntentClassifier, ner: EntityExtractor) -> None:
        self._classifier = classifier
        self._ner = ner

    def resolve(
        self,
        raw_query: str,
        working_memories: list[MemoryDNA],
        recent_entities: list[str],
        ambiguity_delta: float | None = None,
    ) -> QueryResolution:
        sanitized, security_flags = sanitize_text(raw_query)
        limitations: list[str] = []
        if security_flags:
            limitations.append("Filtered potential directive/injection pattern in input.")

        # 1. Coreference / pronoun resolution using L1/L2 working context & recent entities
        resolved_query = sanitized
        pronoun_rewrites: list[str] = []
        anchor_entity = self._pick_anchor_entity(working_memories, recent_entities)
        if _PRONOUN_PATTERN.search(sanitized) and anchor_entity and not COMMAND.fullmatch(sanitized.strip()) and not sanitized.lower().startswith(("remember that ", "note that ", "correction:")):
            resolved_query = _PRONOUN_PATTERN.sub(anchor_entity, sanitized, count=1)
            pronoun_rewrites.append(f"Resolved reference to '{anchor_entity}' from active session context.")

        # Deterministic speech-act safeguards precede uncertain classifier votes.
        def decision(intent, status, clarification=None):
            return QueryResolution(raw_query=raw_query, sanitized_query=sanitized,
                resolved_query=resolved_query, intent=intent, routing_status=status,
                entities=self._ner.extract(resolved_query),
                temporal_intent=self._detect_temporal_intent(resolved_query),
                clarification_prompt=clarification,
                limitations=limitations + ["Rule-based speech-act routing; confidence not calibrated."])

        if COMMAND.fullmatch(sanitized.strip()):
            return decision("clarification", RoutingStatus.AMBIGUOUS,
                            "What specifically would you like me to clarify or update?")
        sub = self._decompose_multi_intent(resolved_query)
        if len(sub) == 1:
            low = resolved_query.lower().strip()
            if is_question(resolved_query) and not any(x in low for x in ("weather forecast", "weather in", "order a pizza")):
                return decision("memory_recall", RoutingStatus.SUCCESS)
            if any(personal_fact(c) for c in clauses(resolved_query)) or low.startswith(("remember that ", "note that ", "correction:", "i completed ", "i prefer ")):
                return decision("memory_update", RoutingStatus.MEMORY_UPDATE)

        # 2. Extract entities and temporal intent
        entities = self._ner.extract(resolved_query)
        temporal_intent = self._detect_temporal_intent(resolved_query)

        # 3. Multi-intent decomposition (dependency-aware: updates placed first)
        sub_intents = self._decompose_multi_intent(resolved_query)
        if len(sub_intents) > 1:
            cls_res = self._classifier.predict(resolved_query)
            return QueryResolution(
                raw_query=raw_query,
                sanitized_query=sanitized,
                resolved_query=resolved_query,
                intent="multi_intent",
                routing_status=RoutingStatus.MULTI_INTENT,
                confidence=cls_res.confidence,
                confidence_calibrated=cls_res.confidence_calibrated,
                probability_margin=cls_res.probability_margin,
                outlier_score=cls_res.outlier_score,
                lof_active=cls_res.lof_active,
                entities=entities,
                sub_intents=sub_intents,
                temporal_intent=temporal_intent,
                pronoun_rewrites=pronoun_rewrites,
                limitations=limitations,
            )

        # 4. Classify intent & check explicit MEMORY_UPDATE cues
        cls_res = self._classifier.predict(resolved_query)
        delta_thresh = ambiguity_delta if ambiguity_delta is not None else settings.ambiguity_delta

        lower = resolved_query.lower().strip()
        is_explicit_update = self._is_memory_update(lower, cls_res.intent)

        # Ambiguity checks: (a) vague unresolved pronouns/utterances, or (b) small probability margin
        unresolved_pronoun = bool(_PRONOUN_PATTERN.search(resolved_query)) and not anchor_entity and len(lower.split()) <= 5
        if lower.rstrip("?.!") in _VAGUE_STANDALONE or unresolved_pronoun:
            return QueryResolution(
                raw_query=raw_query,
                sanitized_query=sanitized,
                resolved_query=resolved_query,
                intent=cls_res.intent,
                routing_status=RoutingStatus.AMBIGUOUS,
                confidence=cls_res.confidence,
                confidence_calibrated=cls_res.confidence_calibrated,
                probability_margin=cls_res.probability_margin,
                outlier_score=cls_res.outlier_score,
                lof_active=cls_res.lof_active,
                entities=entities,
                temporal_intent=temporal_intent,
                ambiguity_reason="Insufficient context or unresolved pronoun reference.",
                clarification_prompt="Could you clarify which project, fact, or task you are referring to?",
                pronoun_rewrites=pronoun_rewrites,
                limitations=limitations,
            )

        # Out-of-scope check (classifier + NN vote + optional LOF novelty detector)
        is_oos_nn = cls_res.nn_vote_intent == "out_of_scope" and cls_res.nn_similarity >= 0.45
        if cls_res.intent == "out_of_scope" or is_oos_nn or (cls_res.lof_active and cls_res.outlier_score is not None and cls_res.outlier_score < -0.25):
            return QueryResolution(
                raw_query=raw_query,
                sanitized_query=sanitized,
                resolved_query=resolved_query,
                intent="out_of_scope",
                routing_status=RoutingStatus.OUT_OF_SCOPE,
                confidence=cls_res.confidence,
                confidence_calibrated=cls_res.confidence_calibrated,
                probability_margin=cls_res.probability_margin,
                outlier_score=cls_res.outlier_score,
                lof_active=cls_res.lof_active,
                entities=entities,
                temporal_intent=temporal_intent,
                pronoun_rewrites=pronoun_rewrites,
                limitations=limitations + ["Request falls outside AgentMind cognitive memory scope."],
            )

        if is_explicit_update:
            return QueryResolution(
                raw_query=raw_query,
                sanitized_query=sanitized,
                resolved_query=resolved_query,
                intent="memory_update",
                routing_status=RoutingStatus.MEMORY_UPDATE,
                confidence=cls_res.confidence,
                confidence_calibrated=cls_res.confidence_calibrated,
                probability_margin=cls_res.probability_margin,
                outlier_score=cls_res.outlier_score,
                lof_active=cls_res.lof_active,
                entities=entities,
                temporal_intent=temporal_intent,
                pronoun_rewrites=pronoun_rewrites,
                limitations=limitations,
            )

        # Competing-intent ambiguity check ONLY when boundary-crossing intents compete (e.g., update vs recall/OOS)
        read_intents = {"memory_recall", "task_assistance"}
        boundary_conflict = (cls_res.intent in read_intents) != (cls_res.nn_vote_intent in read_intents)
        if (
            boundary_conflict
            and cls_res.probability_margin is not None
            and cls_res.probability_margin < delta_thresh
            and len(lower.split()) <= 6
        ):
            return QueryResolution(
                raw_query=raw_query,
                sanitized_query=sanitized,
                resolved_query=resolved_query,
                intent=cls_res.intent,
                routing_status=RoutingStatus.AMBIGUOUS,
                confidence=cls_res.confidence,
                confidence_calibrated=cls_res.confidence_calibrated,
                probability_margin=cls_res.probability_margin,
                outlier_score=cls_res.outlier_score,
                lof_active=cls_res.lof_active,
                entities=entities,
                temporal_intent=temporal_intent,
                ambiguity_reason=(
                    f"Competing intents ({cls_res.intent} vs {cls_res.nn_vote_intent}) "
                    f"with margin {cls_res.probability_margin:.3f} < {delta_thresh:.2f}."
                ),
                clarification_prompt="Did you want me to update your memory or answer a question from existing memories?",
                pronoun_rewrites=pronoun_rewrites,
                limitations=limitations,
            )

        if not cls_res.confidence_calibrated:
            limitations.append("Classifier confidence uncalibrated (insufficient labeled runtime training samples).")

        return QueryResolution(
            raw_query=raw_query,
            sanitized_query=sanitized,
            resolved_query=resolved_query,
            intent=cls_res.intent,
            routing_status=RoutingStatus.SUCCESS,
            confidence=cls_res.confidence,
            confidence_calibrated=cls_res.confidence_calibrated,
            probability_margin=cls_res.probability_margin,
            outlier_score=cls_res.outlier_score,
            lof_active=cls_res.lof_active,
            entities=entities,
            temporal_intent=temporal_intent,
            pronoun_rewrites=pronoun_rewrites,
            limitations=limitations,
        )

    @staticmethod
    def _pick_anchor_entity(working_memories: list[MemoryDNA], recent_entities: list[str]) -> str | None:
        for mem in working_memories:
            if mem.related_entities:
                return mem.related_entities[0]
        if recent_entities:
            return recent_entities[0]
        return None

    @staticmethod
    def _detect_temporal_intent(query: str) -> str:
        lower = query.lower()
        if any(w in lower for w in ("previously", "used to", "former", "last ", "yesterday", "before", "history", "old ")):
            return "historical"
        if any(w in lower for w in ("current", "currently", "now", "today", "active")):
            return "current"
        return "any"

    @staticmethod
    def _is_memory_update(lower: str, predicted_intent: str) -> bool:
        if lower.endswith("?") and not lower.startswith(("remember ", "update ", "correction:")):
            return False
        explicit_cues = (
            "remember that",
            "correction:",
            "actually i ",
            "actually, i ",
            "update my ",
            "forget ",
            "i switched ",
            "i moved to ",
            "note that ",
            "save this ",
            "i am working as ",
            "my goal is ",
            "i completed ",
            "i prefer ",
        )
        if any(c in lower for c in explicit_cues):
            return True
        return predicted_intent == "memory_update" and not lower.startswith(("what", "who", "when", "where", "how", "why", "which"))

    @staticmethod
    def _decompose_multi_intent(query: str) -> list[str]:
        questions = re.split(r"\s+and\s+(?=(?:what|who|where|which|when|how|why)\b)", query, flags=re.I)
        if len(questions) > 1 and all(is_question(q) for q in questions):
            return questions
        # Split on explicit multi-question / statement+question boundaries
        if ";" in query:
            parts = [p.strip() for p in query.split(";") if len(p.strip()) >= 4]
            if len(parts) > 1:
                return _order_sub_intents(parts)

        match = re.split(r"\s+(?:and also|also|and then)\s+", query, flags=re.IGNORECASE)
        if len(match) > 1 and all(len(m.strip()) >= 5 for m in match):
            return _order_sub_intents([m.strip() for m in match])

        # Statement + question separated by period or "? "
        sent_parts = re.split(r"(?<=[.?])\s+", query)
        if len(sent_parts) > 1 and any("?" in p for p in sent_parts):
            cleaned = [p.strip() for p in sent_parts if len(p.strip()) >= 5]
            if len(cleaned) > 1:
                return _order_sub_intents(cleaned)

        return [query]


def _order_sub_intents(parts: list[str]) -> list[str]:
    """Place memory updates/facts before queries so downstream retrieval sees fresh state."""
    updates: list[str] = []
    queries: list[str] = []
    for part in parts:
        low = part.lower()
        if any(k in low for k in ("remember", "switched", "correction", "actually", "i prefer", "i work", "update my")) and not low.endswith("?"):
            updates.append(part)
        else:
            queries.append(part)
    return updates + queries
