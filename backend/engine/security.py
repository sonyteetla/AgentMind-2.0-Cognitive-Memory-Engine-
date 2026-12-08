"""Security, user isolation, sensitive-data protection, prompt-injection defense, and audit logging."""

from __future__ import annotations

import re
from typing import Any

from backend.schemas.cognitive import AuditLogEntry
from backend.schemas.memory import AccessScope, MemoryDNA
from backend.storage.document_store import DocumentStore

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:system|prior)\s+prompts?", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|api[_\s]?key|secret)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
]

_SECRET_PATTERNS = [
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"(mongodb(?:\+srv)?://[^:\s]+:)([^@\s]+)(@)", re.IGNORECASE), r"\1[REDACTED_PASS]\3"),
    (re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*(['\"]?)([A-Za-z0-9_\-]{8,})\2"), r"\1=[REDACTED]"),
]


def sanitize_text(text: str) -> tuple[str, list[str]]:
    """Normalize text and flag/neutralize prompt-injection directives."""
    cleaned = text.replace("\x00", "").strip()
    flags: list[str] = []
    for pat in _INJECTION_PATTERNS:
        if pat.search(cleaned):
            flags.append("prompt_injection_pattern_detected")
            cleaned = pat.sub("[FILTERED_DIRECTIVE]", cleaned)
    return cleaned, flags


def mask_sensitive_data(text: str) -> tuple[str, bool]:
    """Redact credentials, API keys, and passwords before persistent storage."""
    masked = text
    changed = False
    for pat, repl in _SECRET_PATTERNS:
        new_text = pat.sub(repl, masked)
        if new_text != masked:
            changed = True
            masked = new_text
    return masked, changed


def sanitize_memory_for_prompt(content: str) -> str:
    """Wrap stored memory safely so instructions inside memory cannot hijack prompts."""
    cleaned, _ = sanitize_text(content)
    return cleaned


def is_memory_accessible(
    record: MemoryDNA,
    user_id: str,
    session_id: str | None = None,
    requester_roles: list[str] | None = None,
) -> bool:
    """Enforce strict user isolation, session scope, and role permissions."""
    if record.user_id != user_id:
        if record.access_scope != AccessScope.SHARED:
            return False
        if record.access_permissions:
            roles = set(requester_roles or [])
            if not roles.intersection(record.access_permissions):
                return False

    if record.access_scope == AccessScope.SESSION and session_id and record.session_id != session_id:
        return False

    if record.access_permissions and record.user_id == user_id:
        # If explicit permissions are attached and requester_roles supplied, enforce intersection when non-empty
        if requester_roles and not set(requester_roles).intersection(record.access_permissions):
            return False

    return True


class AuditLogger:
    """Persists security and memory-mutation audit events."""

    COLLECTION = "audit_logs"

    def __init__(self, store: DocumentStore) -> None:
        self._store = store

    def log(
        self,
        user_id: str,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        outcome: str = "allowed",
        actor: str = "system",
        details: dict[str, Any] | None = None,
    ) -> AuditLogEntry:
        entry = AuditLogEntry(
            user_id=user_id,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            outcome=outcome,
            details=details or {},
        )
        self._store.insert_one(self.COLLECTION, entry.model_dump(mode="json"))
        return entry

    def list_logs(self, user_id: str, limit: int = 100) -> list[AuditLogEntry]:
        rows = self._store.find_many(
            self.COLLECTION,
            {"user_id": user_id},
            sort=[("timestamp", -1)],
            limit=limit,
        )
        return [AuditLogEntry.model_validate(r) for r in rows]
