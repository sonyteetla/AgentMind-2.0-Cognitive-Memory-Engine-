"""Embedding engine supporting SentenceTransformers, ONNX Runtime, and local 384-d fallback."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

import numpy as np

# Lightweight synonym clusters so deterministic 384-d fallback preserves semantic relatedness
_SYNONYM_GROUPS: dict[str, str] = {
    "role": "occupation",
    "job": "occupation",
    "work": "occupation",
    "working": "occupation",
    "position": "occupation",
    "title": "occupation",
    "career": "occupation",
    "prefer": "preference",
    "prefers": "preference",
    "preference": "preference",
    "like": "preference",
    "favorite": "preference",
    "goal": "goal",
    "aim": "goal",
    "plan": "goal",
    "aspire": "goal",
    "learn": "goal",
    "focus": "goal",
    "want": "goal",
    "wants": "goal",
    "python": "language",
    "java": "language",
    "programming": "language",
    "language": "language",
    "live": "location",
    "lives": "location",
    "city": "location",
    "location": "location",
    "based": "location",
    "bug": "issue",
    "error": "issue",
    "fail": "issue",
    "failed": "issue",
    "failure": "issue",
    "crash": "issue",
    "deploy": "deployment",
    "deployment": "deployment",
    "release": "deployment",
    "project": "project",
    "app": "project",
    "system": "project",
    "previously": "past_time",
    "former": "past_time",
    "before": "past_time",
    "used": "past_time",
    "yesterday": "past_time",
    "current": "present_time",
    "currently": "present_time",
    "now": "present_time",
    "today": "present_time",
}


class EmbeddingEngine:
    """Produces L2-normalized 384-d embeddings with configurable backend."""

    def __init__(
        self,
        backend: str = "auto",
        model_name: str = "all-MiniLM-L6-v2",
        dim: int = 384,
    ) -> None:
        self.dim = dim
        self.requested_backend = backend
        self.model_name = model_name
        self.active_backend = "hashing"
        self.model_version = f"hash-{dim}-v1"
        self._st_model = None
        self._onnx_session = None
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_backend == "hashing":
            return

        if self.requested_backend in {"auto", "sentence_transformers"}:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._st_model = SentenceTransformer(self.model_name, local_files_only=(self.requested_backend == "auto"))
                if self._st_model.get_sentence_embedding_dimension() != self.dim:
                    raise ValueError("Configured embedding dimension does not match model.")
                self.active_backend = "sentence_transformers"
                self.model_version = f"st:{self.model_name}"
                return
            except Exception as exc:
                self._st_model = None
                if self.requested_backend == "sentence_transformers":
                    raise RuntimeError("SentenceTransformer requested but could not load. Install requirements-ai.txt and verify model access.") from exc

        if self.requested_backend == "onnx":
            try:
                import onnxruntime  # noqa: F401

                self.active_backend = "onnx_fallback_hash"
                self.model_version = f"onnx-fallback-{self.dim}-v1"
            except Exception:
                self.active_backend = "hashing"

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    def _hash_embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = self._tokenize(text)
        if not tokens:
            return vec.tolist()

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 1.0))
            if tok in _SYNONYM_GROUPS:
                features.append((f"syn:{_SYNONYM_GROUPS[tok]}", 1.35))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i+3]}", 0.35))
        for i in range(len(tokens) - 1):
            features.append((f"bg:{tokens[i]}_{tokens[i+1]}", 0.85))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            idx = raw % self.dim
            sign = 1.0 if ((raw >> 8) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec.tolist()

    def embed(self, text: str) -> list[float]:
        """Embed a single text into an L2-normalized vector."""
        if self._st_model is not None:
            arr = self._st_model.encode([text], normalize_embeddings=True)[0]
            return [float(x) for x in arr]
        return self._hash_embed(text)

    def embed_batch(self, texts: Iterable[str]) -> list[list[float]]:
        """Embed a sequence of texts."""
        items = list(texts)
        if not items:
            return []
        if self._st_model is not None:
            mats = self._st_model.encode(items, normalize_embeddings=True)
            return [[float(x) for x in row] for row in mats]
        return [self._hash_embed(t) for t in items]

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two equal-length vectors."""
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return max(0.0, min(1.0, dot / (na * nb)))
