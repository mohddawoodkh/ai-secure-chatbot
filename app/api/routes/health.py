"""
/health endpoint — liveness + dependency status check.

Returns per-component status so orchestrators (k8s, ECS) can make
intelligent routing decisions rather than treating the app as binary up/down.
"""

from __future__ import annotations

import time

from fastapi import APIRouter
from openai import AsyncOpenAI

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import ComponentStatus, HealthResponse
from app.rag.retriever import get_vector_store

router = APIRouter(prefix="/health", tags=["health"])
logger = get_logger(__name__)
settings = get_settings()


@router.get("", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    components: dict[str, ComponentStatus] = {}

    # ── Vector store ──────────────────────────────────────────────────────────
    try:
        t0 = time.perf_counter()
        store = get_vector_store()
        doc_count = store.document_count
        components["vector_store"] = ComponentStatus(
            status="ok",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            detail=f"{doc_count} chunks indexed",
        )
    except Exception as exc:
        components["vector_store"] = ComponentStatus(status="down", detail=str(exc))

    # ── OpenAI reachability ───────────────────────────────────────────────────
    try:
        t0 = time.perf_counter()
        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        await client.models.retrieve("gpt-4o-mini")
        components["openai"] = ComponentStatus(
            status="ok",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
    except Exception as exc:
        components["openai"] = ComponentStatus(status="degraded", detail=str(exc))

    overall = (
        "ok"
        if all(c.status == "ok" for c in components.values())
        else "degraded"
    )

    return HealthResponse(
        status=overall,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        components=components,
    )
