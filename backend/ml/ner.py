"""Named Entity Recognition (spaCy + deterministic technical/domain NER)."""

from __future__ import annotations

import re
from typing import Any

_KNOWN_TECH = {
    "python": "TECH",
    "java": "TECH",
    "javascript": "TECH",
    "typescript": "TECH",
    "fastapi": "FRAMEWORK",
    "react": "FRAMEWORK",
    "vite": "TOOL",
    "mongodb": "DATABASE",
    "faiss": "DATABASE",
    "networkx": "LIBRARY",
    "spacy": "LIBRARY",
    "onnx": "RUNTIME",
    "scikit-learn": "LIBRARY",
    "docker": "TOOL",
    "kubernetes": "TOOL",
    "mcp": "PROTOCOL",
    "ai": "DOMAIN",
    "ml": "DOMAIN",
    "agentmind": "PROJECT",
    "graphiti": "PROJECT",
    "hindsight": "PROJECT",
    "nemori": "PROJECT",
    "postgres": "DATABASE",
    "postgresql": "DATABASE",
    "sqlite": "DATABASE",
}

_TIME_WORDS = {
    "today",
    "yesterday",
    "tomorrow",
    "last week",
    "last month",
    "last year",
    "currently",
    "previously",
    "now",
}

_STOP_PROPER = {
    "I",
    "My",
    "Me",
    "The",
    "This",
    "That",
    "What",
    "When",
    "Where",
    "Who",
    "How",
    "Why",
    "Please",
    "Actually",
    "Yes",
    "No",
    "Also",
    "And",
    "But",
}


class EntityExtractor:
    """Hybrid NER combining spaCy (when available) with technical/domain entity patterns."""

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        self._nlp = None
        self.backend = "pattern_ner"
        try:
            import spacy  # type: ignore

            try:
                self._nlp = spacy.load(spacy_model)
                self.backend = f"spacy:{spacy_model}+domain"
            except Exception:
                self._nlp = None
        except Exception:
            self._nlp = None

    def extract(self, text: str) -> list[dict[str, str]]:
        """Extract deduplicated typed entities [{name, type, normalized}]."""
        found: dict[str, dict[str, str]] = {}

        def _add(name: str, ent_type: str) -> None:
            cleaned = name.strip(" .,!?;:\"'")
            if len(cleaned) < 2:
                return
            key = cleaned.lower()
            if key not in found:
                found[key] = {
                    "name": cleaned,
                    "type": ent_type,
                    "normalized": key,
                }

        if self._nlp is not None:
            doc = self._nlp(text)
            for ent in doc.ents:
                _add(ent.text, ent.label_)

        # Domain / technology entities
        lower = text.lower()
        for token_key, ent_type in _KNOWN_TECH.items():
            if re.search(rf"\b{re.escape(token_key)}\b", lower):
                canonical = token_key.upper() if len(token_key) <= 3 else token_key.title()
                if token_key == "fastapi":
                    canonical = "FastAPI"
                elif token_key == "mongodb":
                    canonical = "MongoDB"
                elif token_key == "networkx":
                    canonical = "NetworkX"
                elif token_key == "spacy":
                    canonical = "spaCy"
                elif token_key == "agentmind":
                    canonical = "AgentMind"
                _add(canonical, ent_type)

        # Temporal expressions
        for tw in _TIME_WORDS:
            if re.search(rf"\b{re.escape(tw)}\b", lower):
                _add(tw, "TIME")

        # Roles after common patterns
        role_match = re.search(
            r"\b(?:work(?:ing)? as|role is|job is|became|become|am an?|i'm an?)\s+(?:an?\s+)?([a-zA-Z][a-zA-Z0-9\s\-]{2,35}?)(?=\s+(?:at|in|but|and|now|currently|previously)|[.,;!?]|$)",
            text,
            flags=re.IGNORECASE,
        )
        if role_match:
            role_val = role_match.group(1).strip()
            if len(role_val.split()) <= 5 and role_val.lower() not in {"trying", "able", "going"}:
                _add(role_val, "ROLE")

        # Capitalized multi-word / proper nouns
        for match in re.finditer(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*)\b", text):
            cand = match.group(1)
            if cand not in _STOP_PROPER and len(cand) > 2:
                _add(cand, "ENTITY")

        return list(found.values())

    def extract_dict(self, text: str) -> list[dict[str, Any]]:
        """Alias returning entity metadata dicts."""
        return self.extract(text)
