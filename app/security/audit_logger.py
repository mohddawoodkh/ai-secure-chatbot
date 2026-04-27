"""
Security audit logger.

Writes every blocked request to an append-only JSONL file.
Each record is self-contained and suitable for SIEM ingestion.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from uuid import UUID

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import SecurityAnalysis

logger = get_logger(__name__)
settings = get_settings()


class SecurityAuditLogger:
    def __init__(self, log_path: str | None = None) -> None:
        self._path = Path(log_path or settings.SECURITY_LOG_PATH)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def log_blocked(
        self,
        *,
        request_id: UUID,
        query: str,
        session_id: str | None,
        analysis: SecurityAnalysis,
        client_ip: str | None = None,
    ) -> None:
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "blocked_query",
            "request_id": str(request_id),
            "session_id": session_id,
            "client_ip": client_ip,
            "query_preview": query[:200],  # truncate for PII hygiene
            "query_length": len(query),
            "is_malicious": analysis.is_malicious,
            "confidence": analysis.confidence,
            "threat_category": analysis.threat_category.value,
            "triggered_rules": analysis.triggered_rules,
            "llm_reasoning": analysis.llm_reasoning,
        }
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as exc:
            # Log failure must not crash the request — warn only
            logger.error("audit_log_write_failed", error=str(exc))

        logger.warning(
            "query_blocked",
            request_id=str(request_id),
            threat_category=analysis.threat_category.value,
            confidence=analysis.confidence,
        )

    def log_suspicious(
        self,
        *,
        request_id: UUID,
        query: str,
        session_id: str | None,
        analysis: SecurityAnalysis,
    ) -> None:
        """Log queries that were allowed but raised suspicion flags."""
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "suspicious_query",
            "request_id": str(request_id),
            "session_id": session_id,
            "query_preview": query[:200],
            "confidence": analysis.confidence,
            "threat_category": analysis.threat_category.value,
            "triggered_rules": analysis.triggered_rules,
        }
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as exc:
            logger.error("audit_log_write_failed", error=str(exc))


_audit_logger: SecurityAuditLogger | None = None


def get_audit_logger() -> SecurityAuditLogger:
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = SecurityAuditLogger()
    return _audit_logger
