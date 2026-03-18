"""Benefits Navigator API — /ask and /health endpoints."""

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.config import config
from src.orchestrator import get_orchestrator
from src.processor import get_vector_store

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("benefits_navigator")


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str
    benefit_type: Optional[str] = None  # e.g. "Medical", "401k"


class SourceItem(BaseModel):
    source_file: str
    page_number: Any
    benefit_type: str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    confidence_score: float
    sources: List[SourceItem]
    retrieval_latency_ms: float
    generation_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    bedrock_ok: bool
    chroma_ok: bool
    model: str
    timestamp: str


# ---------------------------------------------------------------------------
# Lifespan — validate Bedrock on startup (mirrors skynet_two startup check)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Benefits Navigator...")
    bedrock_ok = config.validate_bedrock()
    if not bedrock_ok:
        logger.warning("Bedrock validation failed on startup — check AWS credentials.")
    else:
        logger.info("Bedrock connection validated.")
    yield
    logger.info("Benefits Navigator shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Benefits Navigator",
    description="RAG-powered employee benefits assistant.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer an employee's benefits question using retrieved context."""
    orchestrator = get_orchestrator()

    # Retrieval phase — timed separately
    t0 = time.perf_counter()
    query_embedding = orchestrator._embedder.embed([request.question])[0]
    where = {"benefit_type": request.benefit_type} if request.benefit_type else None
    result = orchestrator._vector_store.query(
        query_embedding=query_embedding,
        top_k=config.top_k,
        where=where,
    )
    retrieval_latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(
        "retrieval_latency=%.2fms chunks_retrieved=%d question=%r",
        retrieval_latency_ms,
        len(result.documents),
        request.question,
    )

    # Generation phase — timed separately
    t1 = time.perf_counter()
    response = orchestrator.query(request.question, benefit_type=request.benefit_type)
    generation_latency_ms = (time.perf_counter() - t1) * 1000

    logger.info(
        "generation_latency=%.2fms confidence=%.4f service_unavailable=%s",
        generation_latency_ms,
        response["confidence_score"],
        response["service_unavailable"],
    )

    if response["service_unavailable"]:
        raise HTTPException(status_code=503, detail=response["answer"])

    return AskResponse(
        answer=response["answer"],
        confidence_score=response["confidence_score"],
        sources=[SourceItem(**s) for s in response["sources"]],
        retrieval_latency_ms=round(retrieval_latency_ms, 2),
        generation_latency_ms=round(generation_latency_ms, 2),
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Check Bedrock and ChromaDB connectivity."""
    bedrock_ok = config.validate_bedrock()

    chroma_ok = False
    try:
        get_vector_store()
        chroma_ok = True
    except Exception as e:
        logger.warning("ChromaDB health check failed: %s", e)

    overall = "ok" if bedrock_ok and chroma_ok else "degraded"

    return HealthResponse(
        status=overall,
        bedrock_ok=bedrock_ok,
        chroma_ok=chroma_ok,
        model=config.bedrock_model_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=503,
        content={"detail": "Service Unavailable. Please try again later."},
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
