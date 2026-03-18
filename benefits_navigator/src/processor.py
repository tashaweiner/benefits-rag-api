"""Document processing module — chunk, embed, and store benefits documents."""

import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from src.config import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data shapes
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A raw document to be ingested."""
    text: str
    benefit_type: str   # e.g. "Medical", "401k", "Dental"
    source_file: str    # e.g. "2024_benefits_guide.pdf"
    page_number: int


@dataclass
class QueryResult:
    """Results returned from a vector store query."""
    documents: List[str]
    metadatas: List[Dict[str, Any]]
    distances: List[float]
    ids: List[str]


# ---------------------------------------------------------------------------
# Abstract interfaces — swap embedder or vector store without touching
# orchestrator.py
# ---------------------------------------------------------------------------

class Embedder(ABC):
    """Converts text into dense vector embeddings."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts. Returns one vector per text."""
        ...


class VectorStore(ABC):
    """Stores and retrieves embedded chunks."""

    @abstractmethod
    def add(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        ids: List[str],
    ) -> None:
        """Persist a batch of chunks with their embeddings and metadata."""
        ...

    @abstractmethod
    def query(
        self,
        query_embedding: List[float],
        top_k: int,
        where: Optional[Dict[str, Any]] = None,
    ) -> QueryResult:
        """
        Retrieve the top_k most similar chunks.

        Args:
            query_embedding: Vector representation of the query.
            top_k: Number of results to return.
            where: Optional ChromaDB metadata filter
                   e.g. {"benefit_type": "Medical"}
        """
        ...


# ---------------------------------------------------------------------------
# Concrete: SentenceTransformer embedder
# ---------------------------------------------------------------------------

class SentenceTransformerEmbedder(Embedder):
    """
    Embedder using sentence-transformers/all-MiniLM-L6-v2.

    Lightweight (22M params), runs on CPU — same model chosen in
    scrolls-of-retrieval/gameplan.md for local, privacy-safe embedding.
    """

    def __init__(self, model_name: str = config.embed_model):
        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        vectors = self._model.encode(texts, show_progress_bar=False)
        return vectors.tolist()


# ---------------------------------------------------------------------------
# Concrete: ChromaDB vector store
# ---------------------------------------------------------------------------

class ChromaVectorStore(VectorStore):
    """
    Persistent ChromaDB collection with cosine similarity.

    Uses hnsw:space=cosine so distances are in [0, 1] where 0 = identical.
    This makes the confidence score calculation in orchestrator.py simple:
        confidence = 1.0 - distance
    """

    def __init__(self, path: str = config.chroma_path, collection_name: str = config.collection_name):
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "ChromaDB collection '%s' ready at %s (%d existing chunks)",
            collection_name,
            path,
            self._collection.count(),
        )

    def add(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        ids: List[str],
    ) -> None:
        self._collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        logger.info("Stored %d chunks in ChromaDB", len(texts))

    def query(
        self,
        query_embedding: List[float],
        top_k: int,
        where: Optional[Dict[str, Any]] = None,
    ) -> QueryResult:
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        return QueryResult(
            documents=raw["documents"][0],
            metadatas=raw["metadatas"][0],
            distances=raw["distances"][0],
            ids=raw["ids"][0],
        )


# ---------------------------------------------------------------------------
# DocumentProcessor — orchestrates split → embed → store
# ---------------------------------------------------------------------------

class DocumentProcessor:
    """
    Ingests raw benefit documents into the vector store.

    Pipeline per document:
        1. RecursiveCharacterTextSplitter (300 words, 30-word overlap)
        2. Batch embed all chunks via Embedder
        3. Store chunks + metadata in VectorStore
    """

    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        self._embedder = embedder
        self._vector_store = vector_store
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size_words,
            chunk_overlap=config.chunk_overlap_words,
            length_function=lambda text: len(text.split()),  # word-count based
        )

    def ingest(self, document: Document) -> int:
        """
        Chunk, embed, and store a single document.

        Returns:
            Number of chunks stored.
        """
        chunks = self._splitter.split_text(document.text)
        if not chunks:
            logger.warning("No chunks produced for %s", document.source_file)
            return 0

        logger.info(
            "Split '%s' (p.%d) into %d chunks",
            document.source_file,
            document.page_number,
            len(chunks),
        )

        embeddings = self._embedder.embed(chunks)

        metadatas = [
            {
                "benefit_type": document.benefit_type,
                "source_file": document.source_file,
                "page_number": document.page_number,
            }
            for _ in chunks
        ]

        # Stable, unique IDs: file + page + chunk index + short uuid
        ids = [
            f"{document.source_file}_p{document.page_number}_c{i}_{uuid.uuid4().hex[:6]}"
            for i in range(len(chunks))
        ]

        self._vector_store.add(chunks, embeddings, metadatas, ids)
        return len(chunks)

    def ingest_many(self, documents: List[Document]) -> int:
        """Ingest a list of documents. Returns total chunks stored."""
        total = sum(self.ingest(doc) for doc in documents)
        logger.info("Ingestion complete — %d total chunks stored", total)
        return total


# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------

_embedder: Optional[Embedder] = None
_vector_store: Optional[VectorStore] = None
_processor: Optional[DocumentProcessor] = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformerEmbedder()
    return _embedder


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = ChromaVectorStore()
    return _vector_store


def get_processor() -> DocumentProcessor:
    global _processor
    if _processor is None:
        _processor = DocumentProcessor(
            embedder=get_embedder(),
            vector_store=get_vector_store(),
        )
    return _processor
