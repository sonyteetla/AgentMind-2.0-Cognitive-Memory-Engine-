"""FAISS-backed local vector index with user isolation and atomic persistence."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    """Thread-safe FAISS IndexFlatIP store mapping memory IDs and user scopes."""

    def __init__(self, data_dir: Path, dim: int = 384) -> None:
        self._dir = data_dir / "faiss"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._dim = dim
        self._index_path = self._dir / "memories.index"
        self._meta_path = self._dir / "memories_meta.json"
        self._lock = threading.RLock()
        self._items: list[dict[str, str]] = []  # [{memory_id, user_id}]
        self._vectors: list[list[float]] = []
        self._index = faiss.IndexFlatIP(self._dim)
        self._load()

    def _normalize(self, vec: list[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        if arr.shape[1] != self._dim:
            padded = np.zeros((1, self._dim), dtype=np.float32)
            take = min(self._dim, arr.shape[1])
            padded[0, :take] = arr[0, :take]
            arr = padded
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr /= norm
        return arr

    def _load(self) -> None:
        if self._meta_path.exists() and self._index_path.exists():
            try:
                payload = json.loads(self._meta_path.read_text(encoding="utf-8"))
                self._items = payload.get("items", [])
                self._vectors = payload.get("vectors", [])
                self._index = faiss.read_index(str(self._index_path))
                if self._index.ntotal != len(self._items):
                    self._rebuild_index()
            except Exception:
                self._items = []
                self._vectors = []
                self._index = faiss.IndexFlatIP(self._dim)

    def _save(self) -> None:
        faiss.write_index(self._index, str(self._index_path))
        tmp = self._meta_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"items": self._items, "vectors": self._vectors}),
            encoding="utf-8",
        )
        tmp.replace(self._meta_path)

    def _rebuild_index(self) -> None:
        self._index = faiss.IndexFlatIP(self._dim)
        if self._vectors:
            mat = np.vstack([self._normalize(v) for v in self._vectors])
            self._index.add(mat)

    def upsert(self, memory_id: str, user_id: str, embedding: list[float]) -> None:
        """Add or replace a memory vector in the FAISS index."""
        with self._lock:
            norm_vec = self._normalize(embedding)
            existing_idx = next(
                (i for i, item in enumerate(self._items) if item["memory_id"] == memory_id),
                None,
            )
            if existing_idx is not None:
                self._items[existing_idx] = {"memory_id": memory_id, "user_id": user_id}
                self._vectors[existing_idx] = norm_vec[0].tolist()
                self._rebuild_index()
            else:
                self._items.append({"memory_id": memory_id, "user_id": user_id})
                self._vectors.append(norm_vec[0].tolist())
                self._index.add(norm_vec)
            self._save()

    def remove(self, memory_ids: list[str]) -> int:
        """Remove deleted/superseded memory IDs from FAISS and rebuild cleanly."""
        if not memory_ids:
            return 0
        target = set(memory_ids)
        with self._lock:
            new_items: list[dict[str, str]] = []
            new_vectors: list[list[float]] = []
            removed = 0
            for item, vec in zip(self._items, self._vectors):
                if item["memory_id"] in target:
                    removed += 1
                else:
                    new_items.append(item)
                    new_vectors.append(vec)
            if removed:
                self._items = new_items
                self._vectors = new_vectors
                self._rebuild_index()
                self._save()
            return removed

    def search(self, query_embedding: list[float], user_id: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return [(memory_id, cosine_similarity)] filtered strictly to user_id."""
        with self._lock:
            if self._index.ntotal == 0:
                return []
            q = self._normalize(query_embedding)
            k = min(self._index.ntotal, max(top_k * 5, 25))
            scores, indices = self._index.search(q, k)
            results: list[tuple[str, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._items):
                    continue
                meta = self._items[idx]
                if meta["user_id"] != user_id:
                    continue
                results.append((meta["memory_id"], float(max(0.0, score))))
                if len(results) >= top_k:
                    break
            return results
