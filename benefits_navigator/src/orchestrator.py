"""RAG orchestrator — retrieve relevant chunks then generate a grounded answer."""

import logging
from typing import Any, Dict, List, Optional

from src.client import LLMClient, get_llm_client
from src.config import config
from src.processor import Embedder, QueryResult, VectorStore, get_embedder, get_vector_store

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a Benefits Assistant. Answer ONLY using the provided context. "
    "If the answer is not there, say you don't know. "
    "Always cite the [Source File] and [Page]."
)


def _build_context(result: QueryResult) -> str:
    """Format retrieved chunks into a numbered context block for the LLM."""
    sections = []
    for i, (doc, meta) in enumerate(zip(result.documents, result.metadatas), start=1):
        source = meta.get("source_file", "unknown")
        page = meta.get("page_number", "?")
        benefit = meta.get("benefit_type", "")
        sections.append(
            f"[{i}] Source File: {source} | Page: {page} | Type: {benefit}\n{doc}"
        )
    return "\n\n".join(sections)


def _confidence_score(distances: List[float]) -> float:
    """
    Convert cosine distances to a confidence score in [0.0, 1.0].

    ChromaDB cosine distance: 0 = identical, 1 = orthogonal.
    Confidence = 1 - avg(distances), clamped to [0, 1].
    """
    if not distances:
        return 0.0
    avg_distance = sum(distances) / len(distances)
    return round(max(0.0, min(1.0, 1.0 - avg_distance)), 4)


class RAGOrchestrator:
    """
    Ties retrieval and generation together.

    Dependencies are injected so the orchestrator is fully testable
    and swappable — mirrors AgentFactory pattern from super_travel_agent.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        embedder: Embedder,
        vector_store: VectorStore,
    ):
        self._llm = llm_client
        self._embedder = embedder
        self._vector_store = vector_store

    def query(
        self,
        question: str,
        benefit_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run the full RAG pipeline for a user question.

        Args:
            question: The employee's question about their benefits.
            benefit_type: Optional filter e.g. "Medical", "401k".

        Returns:
            {
                answer (str),
                confidence_score (float),
                sources (list of {source_file, page_number, benefit_type, snippet}),
                service_unavailable (bool),
            }
        """
        # 1. Embed the question
        query_embedding = self._embedder.embed([question])[0]

        # 2. Retrieve top-k chunks, with optional metadata filter
        where = {"benefit_type": benefit_type} if benefit_type else None
        result = self._vector_store.query(
            query_embedding=query_embedding,
            top_k=config.top_k,
            where=where,
        )

        if not result.documents:
            logger.warning("No chunks retrieved for question: %s", question)
            return {
                "answer": "I don't know. No relevant benefits information was found.",
                "confidence_score": 0.0,
                "sources": [],
                "service_unavailable": False,
            }

        # 3. Build context block and call LLM
        context = _build_context(result)
        user_message = f"Context:\n{context}\n\nQuestion: {question}"

        llm_response = self._llm.chat(
            system_prompt=SYSTEM_PROMPT,
            user_message=user_message,
        )

        # 4. Assemble response
        sources = [
            {
                "source_file": meta.get("source_file", "unknown"),
                "page_number": meta.get("page_number", "?"),
                "benefit_type": meta.get("benefit_type", ""),
                "snippet": doc[:200],
            }
            for doc, meta in zip(result.documents, result.metadatas)
        ]

        return {
            "answer": llm_response["content"],
            "confidence_score": _confidence_score(result.distances),
            "sources": sources,
            "service_unavailable": llm_response["service_unavailable"],
        }


# ---------------------------------------------------------------------------
# Lazy singleton
# ---------------------------------------------------------------------------

_orchestrator: Optional[RAGOrchestrator] = None


def get_orchestrator() -> RAGOrchestrator:
    """Return the shared orchestrator, creating it on first call."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = RAGOrchestrator(
            llm_client=get_llm_client(),
            embedder=get_embedder(),
            vector_store=get_vector_store(),
        )
    return _orchestrator
