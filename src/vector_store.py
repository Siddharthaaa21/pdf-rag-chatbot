"""FAISS vector store wrapper for semantic search over PDF chunks."""

from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import DEFAULT_TOP_K


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved PDF chunk with its citation metadata and similarity distance."""

    chunk_id: str
    page: int
    source: str
    content: str
    score: float


def build_vector_store(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    """Build an in-memory FAISS index from chunked PDF documents."""
    if not chunks:
        raise ValueError("Cannot build vector store from an empty chunk list.")
    return FAISS.from_documents(chunks, embeddings)


def semantic_search(vector_store: FAISS, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
    """Run semantic similarity search and return normalized RetrievedChunk records."""
    results = vector_store.similarity_search_with_score(query, k=top_k)
    retrieved: list[RetrievedChunk] = []
    for idx, (doc, score) in enumerate(results, start=1):
        retrieved.append(
            RetrievedChunk(
                chunk_id=str(doc.metadata.get("chunk_id") or f"C{idx}"),
                page=int(doc.metadata.get("page", 0)),
                source=str(doc.metadata.get("source", "document.pdf")),
                content=doc.page_content.strip(),
                score=float(score),
            )
        )
    return retrieved
