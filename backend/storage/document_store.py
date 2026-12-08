"""Document persistence abstraction supporting MongoDB and atomic local JSON fallback."""

from __future__ import annotations

import json
import re
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import PyMongoError


def _serialize(value: Any) -> Any:
    """Recursively convert datetime objects to ISO strings for JSON persistence."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize(v) for v in value]
    return value


def _get_nested(doc: dict[str, Any], path: str) -> Any:
    """Resolve dotted field paths like 'temporal.valid_to'."""
    curr: Any = doc
    for part in path.split("."):
        if not isinstance(curr, dict) or part not in curr:
            return None
        curr = curr[part]
    return curr


def _set_nested(doc: dict[str, Any], path: str, value: Any) -> None:
    """Set dotted field path in a dict."""
    parts = path.split(".")
    curr = doc
    for part in parts[:-1]:
        if part not in curr or not isinstance(curr[part], dict):
            curr[part] = {}
        curr = curr[part]
    curr[parts[-1]] = value


def _coerce_comparable(val: Any) -> Any:
    """Normalize ISO datetime strings for range comparisons."""
    if isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val
    if isinstance(val, str) and len(val) >= 19 and "T" in val:
        try:
            dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
        except ValueError:
            return val
    return val


def _matches_filter(doc: dict[str, Any], filt: dict[str, Any] | None) -> bool:
    """Evaluate a Mongo-style query filter against a document."""
    if not filt:
        return True
    for key, expected in filt.items():
        if key == "$or":
            if not any(_matches_filter(doc, sub) for sub in expected):
                return False
            continue
        if key == "$and":
            if not all(_matches_filter(doc, sub) for sub in expected):
                return False
            continue

        actual = _get_nested(doc, key)
        if isinstance(expected, dict):
            for op, target in expected.items():
                if op == "$in":
                    if isinstance(actual, list):
                        if not any(item in target for item in actual):
                            return False
                    elif actual not in target:
                        return False
                elif op == "$nin":
                    if isinstance(actual, list):
                        if any(item in target for item in actual):
                            return False
                    elif actual in target:
                        return False
                elif op == "$ne":
                    if actual == target:
                        return False
                elif op in {"$gte", "$lte", "$gt", "$lt"}:
                    if actual is None:
                        return False
                    a_cmp = _coerce_comparable(actual)
                    t_cmp = _coerce_comparable(target)
                    try:
                        if op == "$gte" and not (a_cmp >= t_cmp):
                            return False
                        if op == "$lte" and not (a_cmp <= t_cmp):
                            return False
                        if op == "$gt" and not (a_cmp > t_cmp):
                            return False
                        if op == "$lt" and not (a_cmp < t_cmp):
                            return False
                    except TypeError:
                        return False
                elif op == "$regex":
                    flags = re.IGNORECASE if expected.get("$options") == "i" else 0
                    if not isinstance(actual, str) or not re.search(target, actual, flags):
                        return False
                elif op == "$options":
                    continue
        else:
            if isinstance(actual, list) and not isinstance(expected, list):
                if expected not in actual:
                    return False
            elif _coerce_comparable(actual) != _coerce_comparable(expected):
                return False
    return True


class DocumentStore:
    """Base interface for persistent document collections."""

    backend_name: str = "base"

    def insert_one(self, collection: str, doc: dict[str, Any]) -> None:
        raise NotImplementedError

    def find_one(self, collection: str, filt: dict[str, Any] | None = None) -> dict[str, Any] | None:
        raise NotImplementedError

    def find_many(
        self,
        collection: str,
        filt: dict[str, Any] | None = None,
        sort: list[tuple[str, int]] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def update_one(
        self,
        collection: str,
        filt: dict[str, Any],
        update: dict[str, Any],
        upsert: bool = False,
    ) -> bool:
        raise NotImplementedError

    def delete_one(self, collection: str, filt: dict[str, Any]) -> int:
        raise NotImplementedError

    def delete_many(self, collection: str, filt: dict[str, Any]) -> int:
        raise NotImplementedError

    def count(self, collection: str, filt: dict[str, Any] | None = None) -> int:
        raise NotImplementedError


class LocalDocumentStore(DocumentStore):
    """Thread-safe JSON-backed document store mirroring MongoDB collection semantics."""

    backend_name = "local_document_store"

    def __init__(self, base_dir: Path) -> None:
        self._dir = base_dir / "collections"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: dict[str, list[dict[str, Any]]] = {}

    def _path_for(self, collection: str) -> Path:
        return self._dir / f"{collection}.json"

    def _load(self, collection: str) -> list[dict[str, Any]]:
        if collection in self._cache:
            return self._cache[collection]
        path = self._path_for(collection)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self._cache[collection] = data if isinstance(data, list) else []
            except (json.JSONDecodeError, OSError):
                self._cache[collection] = []
        else:
            self._cache[collection] = []
        return self._cache[collection]

    def _flush(self, collection: str) -> None:
        path = self._path_for(collection)
        tmp = path.with_suffix(".json.tmp")
        payload = json.dumps(self._cache.get(collection, []), ensure_ascii=False, indent=2)
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)

    def insert_one(self, collection: str, doc: dict[str, Any]) -> None:
        with self._lock:
            items = self._load(collection)
            items.append(_serialize(deepcopy(doc)))
            self._flush(collection)

    def find_one(self, collection: str, filt: dict[str, Any] | None = None) -> dict[str, Any] | None:
        with self._lock:
            for item in self._load(collection):
                if _matches_filter(item, filt):
                    return deepcopy(item)
        return None

    def find_many(
        self,
        collection: str,
        filt: dict[str, Any] | None = None,
        sort: list[tuple[str, int]] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            results = [deepcopy(item) for item in self._load(collection) if _matches_filter(item, filt)]
            if sort:
                for field, direction in reversed(sort):
                    results.sort(
                        key=lambda d: (
                            _get_nested(d, field) is None,
                            str(_get_nested(d, field) or ""),
                        ),
                        reverse=(direction < 0),
                    )
            if limit is not None and limit >= 0:
                results = results[:limit]
            return results

    def update_one(
        self,
        collection: str,
        filt: dict[str, Any],
        update: dict[str, Any],
        upsert: bool = False,
    ) -> bool:
        with self._lock:
            items = self._load(collection)
            for idx, item in enumerate(items):
                if _matches_filter(item, filt):
                    self._apply_update(item, update)
                    items[idx] = _serialize(item)
                    self._flush(collection)
                    return True
            if upsert:
                new_doc = {k: v for k, v in filt.items() if not k.startswith("$")}
                self._apply_update(new_doc, update)
                items.append(_serialize(new_doc))
                self._flush(collection)
                return True
            return False

    @staticmethod
    def _apply_update(doc: dict[str, Any], update: dict[str, Any]) -> None:
        if "$set" in update:
            for k, v in update["$set"].items():
                _set_nested(doc, k, _serialize(v))
        if "$inc" in update:
            for k, delta in update["$inc"].items():
                curr = _get_nested(doc, k) or 0
                _set_nested(doc, k, curr + delta)
        if not any(k.startswith("$") for k in update):
            for k, v in update.items():
                doc[k] = _serialize(v)

    def delete_one(self, collection: str, filt: dict[str, Any]) -> int:
        with self._lock:
            items = self._load(collection)
            for idx, item in enumerate(items):
                if _matches_filter(item, filt):
                    items.pop(idx)
                    self._flush(collection)
                    return 1
            return 0

    def delete_many(self, collection: str, filt: dict[str, Any]) -> int:
        with self._lock:
            items = self._load(collection)
            kept = [item for item in items if not _matches_filter(item, filt)]
            removed = len(items) - len(kept)
            if removed:
                self._cache[collection] = kept
                self._flush(collection)
            return removed

    def count(self, collection: str, filt: dict[str, Any] | None = None) -> int:
        with self._lock:
            if not filt:
                return len(self._load(collection))
            return sum(1 for item in self._load(collection) if _matches_filter(item, filt))


class MongoDocumentStore(DocumentStore):
    """PyMongo-backed persistent store with automatic index management."""

    backend_name = "mongodb"

    def __init__(self, uri: str, db_name: str) -> None:
        self._client = MongoClient(uri, serverSelectionTimeoutMS=1500)
        self._client.admin.command("ping")
        self._db = self._client[db_name]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self._db["memories"].create_index([("user_id", ASCENDING), ("memory_id", ASCENDING)], unique=True)
        self._db["memories"].create_index([("user_id", ASCENDING), ("status", ASCENDING), ("storage_tier", ASCENDING)])
        self._db["memories"].create_index([("user_id", ASCENDING), ("memory_type", ASCENDING), ("created_at", DESCENDING)])
        self._db["kg_entities"].create_index([("user_id", ASCENDING), ("entity_id", ASCENDING)], unique=True)
        self._db["kg_edges"].create_index([("user_id", ASCENDING), ("relation_id", ASCENDING)], unique=True)
        self._db["decision_traces"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])

    @staticmethod
    def _clean(doc: dict[str, Any] | None) -> dict[str, Any] | None:
        if doc is None:
            return None
        doc.pop("_id", None)
        return doc

    def insert_one(self, collection: str, doc: dict[str, Any]) -> None:
        self._db[collection].insert_one(deepcopy(doc))

    def find_one(self, collection: str, filt: dict[str, Any] | None = None) -> dict[str, Any] | None:
        return self._clean(self._db[collection].find_one(filt or {}))

    def find_many(
        self,
        collection: str,
        filt: dict[str, Any] | None = None,
        sort: list[tuple[str, int]] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        cursor = self._db[collection].find(filt or {})
        if sort:
            cursor = cursor.sort(sort)
        if limit is not None and limit > 0:
            cursor = cursor.limit(limit)
        return [self._clean(d) for d in cursor if d is not None]

    def update_one(
        self,
        collection: str,
        filt: dict[str, Any],
        update: dict[str, Any],
        upsert: bool = False,
    ) -> bool:
        mod = update if any(k.startswith("$") for k in update) else {"$set": update}
        res = self._db[collection].update_one(filt, mod, upsert=upsert)
        return bool(res.matched_count or res.upserted_id)

    def delete_one(self, collection: str, filt: dict[str, Any]) -> int:
        return int(self._db[collection].delete_one(filt).deleted_count)

    def delete_many(self, collection: str, filt: dict[str, Any]) -> int:
        return int(self._db[collection].delete_many(filt).deleted_count)

    def count(self, collection: str, filt: dict[str, Any] | None = None) -> int:
        return int(self._db[collection].count_documents(filt or {}))


def create_document_store(storage_mode: str, mongodb_uri: str, mongodb_db: str, data_dir: Path) -> DocumentStore:
    """Instantiate MongoDB store when available or fall back cleanly to LocalDocumentStore."""
    if storage_mode == "local":
        return LocalDocumentStore(data_dir)
    try:
        return MongoDocumentStore(mongodb_uri, mongodb_db)
    except PyMongoError:
        if storage_mode == "mongodb":
            raise
        return LocalDocumentStore(data_dir)
