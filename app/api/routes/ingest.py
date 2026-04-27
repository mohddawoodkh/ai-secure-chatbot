"""
/ingest endpoint — upload documents into the RAG knowledge base.

Accepts PDF and plain-text files up to 50 MB.
"""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, HTTPException, UploadFile, status

from app.core.logging import get_logger
from app.models.schemas import IngestResponse, IngestStatus
from app.rag.ingestion import get_ingestion_pipeline

router = APIRouter(prefix="/ingest", tags=["ingest"])
logger = get_logger(__name__)

_MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
_ALLOWED_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "text/x-rst",
    "application/octet-stream",  # fallback for some clients
}


@router.post("", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(file: UploadFile) -> IngestResponse:
    request_id = uuid4()

    if file.content_type not in _ALLOWED_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported content type: {file.content_type}. Allowed: PDF, TXT, MD",
        )

    content = await file.read()
    if len(content) > _MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File exceeds 50 MB limit.",
        )

    filename = file.filename or "unknown"
    pipeline = get_ingestion_pipeline()

    try:
        chunks_created, message = await pipeline.ingest(filename, content)
        status_val = IngestStatus.SUCCESS if chunks_created > 0 else IngestStatus.PARTIAL
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        logger.error("ingest_error", filename=filename, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Ingestion failed. Check server logs.",
        )

    logger.info(
        "document_ingested",
        request_id=str(request_id),
        filename=filename,
        chunks=chunks_created,
    )

    return IngestResponse(
        request_id=request_id,
        filename=filename,
        status=status_val,
        chunks_created=chunks_created,
        message=message,
    )
