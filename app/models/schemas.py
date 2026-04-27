"""
Pydantic v2 request/response schemas — single source of truth for the API contract.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


# ── Enums ─────────────────────────────────────────────────────────────────────


class ThreatCategory(str, Enum):
    JAILBREAK = "jailbreak"
    PROMPT_INJECTION = "prompt_injection"
    ROLE_OVERRIDE = "role_override"
    SAFETY_BYPASS = "safety_bypass"
    INSTRUCTION_IGNORE = "instruction_ignore"
    HARMFUL_CONTENT = "harmful_content"
    NONE = "none"


class IngestStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


# ── Security ──────────────────────────────────────────────────────────────────


class SecurityAnalysis(BaseModel):
    is_malicious: bool
    confidence: float = Field(ge=0.0, le=1.0)
    threat_category: ThreatCategory
    triggered_rules: List[str] = Field(default_factory=list)
    llm_reasoning: Optional[str] = None


# ── Chat ──────────────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096, description="User query")
    session_id: Optional[str] = Field(default=None, description="Optional session identifier")
    top_k: Optional[int] = Field(default=None, ge=1, le=20, description="Override top-k retrieval")

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        return v.strip()


class RetrievedChunk(BaseModel):
    content: str
    source: str
    score: float = Field(ge=0.0, le=1.0)
    page: Optional[int] = None


class ChatResponse(BaseModel):
    request_id: UUID = Field(default_factory=uuid4)
    answer: str
    sources: List[RetrievedChunk] = Field(default_factory=list)
    security: SecurityAnalysis
    blocked: bool
    latency_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Ingest ────────────────────────────────────────────────────────────────────


class IngestResponse(BaseModel):
    request_id: UUID = Field(default_factory=uuid4)
    filename: str
    status: IngestStatus
    chunks_created: int
    message: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Health ────────────────────────────────────────────────────────────────────


class ComponentStatus(BaseModel):
    status: str  # "ok" | "degraded" | "down"
    latency_ms: Optional[float] = None
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    components: dict[str, ComponentStatus]
