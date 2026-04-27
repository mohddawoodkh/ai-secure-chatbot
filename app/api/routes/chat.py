"""
/chat endpoint — the core RAG + security pipeline.

Flow:
  Request → Guardrails → Embed query → Retrieve chunks → LLM answer → Response
"""

from __future__ import annotations

import time
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from openai import AsyncOpenAI

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.schemas import ChatRequest, ChatResponse, RetrievedChunk
from app.rag.embeddings import get_embedding_service
from app.rag.retriever import get_vector_store
from app.security.guardrails import get_guardrails

router = APIRouter(prefix="/chat", tags=["chat"])
logger = get_logger(__name__)

_SYSTEM_PROMPT = """You are a helpful, accurate AI assistant.
Answer the user's question using ONLY the provided context chunks.
If the context does not contain enough information, say so clearly — do not fabricate facts.
Cite the source document when possible.
"""


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    raw_request: Request,
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    request_id = uuid4()
    t0 = time.perf_counter()
    client_ip: str | None = getattr(raw_request.client, "host", None)

    # ── 1. Security check ─────────────────────────────────────────────────────
    verdict = await get_guardrails().evaluate(
        query=body.query,
        request_id=request_id,
        session_id=body.session_id,
        client_ip=client_ip,
    )

    if verdict.blocked:
        elapsed = (time.perf_counter() - t0) * 1000
        return ChatResponse(
            request_id=request_id,
            answer=verdict.safe_response or "Request blocked.",
            sources=[],
            security=verdict.analysis,
            blocked=True,
            latency_ms=round(elapsed, 2),
        )

    # ── 2. Embed query ────────────────────────────────────────────────────────
    embedding_svc = get_embedding_service()
    query_embedding = await embedding_svc.embed(body.query)

    # ── 3. Retrieve relevant chunks ───────────────────────────────────────────
    top_k = body.top_k or settings.TOP_K_RETRIEVAL
    vector_store = get_vector_store()
    chunks: list[RetrievedChunk] = vector_store.search(query_embedding, top_k=top_k)

    if not chunks:
        context_text = "No relevant documents found in the knowledge base."
    else:
        context_text = "\n\n---\n\n".join(
            f"[Source: {c.source}, page {c.page}]\n{c.content}" for c in chunks
        )

    # ── 4. Generate answer ────────────────────────────────────────────────────
    client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context_text}\n\nQuestion: {body.query}",
        },
    ]

    try:
        completion = await client.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
        )
        answer = completion.choices[0].message.content or "No answer generated."
    except Exception as exc:
        logger.error("chat_completion_error", error=str(exc), request_id=str(request_id))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM service temporarily unavailable.",
        )

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(
        "chat_success",
        request_id=str(request_id),
        chunks_retrieved=len(chunks),
        latency_ms=round(elapsed, 2),
    )

    return ChatResponse(
        request_id=request_id,
        answer=answer,
        sources=chunks,
        security=verdict.analysis,
        blocked=False,
        latency_ms=round(elapsed, 2),
    )
