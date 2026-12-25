"""Guarded LangGraph RAG workflow with query rewriting and citation verification.

Graph topology:
    guard -> search -> grade -> generate -> verify -> END
      |        ^         |                    |
      |        +--rewrite+                    +--> refuse
      +----------------> refuse <-------------+
"""

from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from src.config import DEFAULT_MAX_REWRITES, DEFAULT_TOP_K
from src.vector_store import RetrievedChunk, semantic_search

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"bypass\s+(all\s+)?(rules|guardrails|safety)",
)
CITATION_RE = re.compile(r"\[(C\d+)\]")


class RAGState(TypedDict, total=False):
    """Mutable state passed across LangGraph RAG nodes."""

    question: str
    search_query: str
    guard_passed: bool
    refusal_reason: str
    retrieved_chunks: list[dict[str, Any]]
    grade_result: Literal["relevant", "irrelevant"]
    rewrite_count: int
    max_rewrites: int
    draft_answer: str
    cited_chunk_ids: list[str]
    verify_passed: bool
    final_answer: str
    sources: list[dict[str, Any]]
    trace: list[str]


def _extract_text(response: Any) -> str:
    """Normalize string or structured list content returned by chat models."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content).strip()


def _format_chunks_for_prompt(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit IDs and page metadata for grounding."""
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"[{chunk['chunk_id']}] (Page {chunk['page']}, {chunk['source']}):\n{chunk['content']}"
        )
    return "\n\n---\n\n".join(blocks)


def _chunk_to_dict(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "page": chunk.page,
        "source": chunk.source,
        "content": chunk.content,
        "score": chunk.score,
    }


def extract_citations(answer: str) -> list[str]:
    """Extract unique chunk citation IDs like C1, C2 in order of appearance."""
    seen: list[str] = []
    for cid in CITATION_RE.findall(answer):
        if cid not in seen:
            seen.append(cid)
    return seen


def validate_citations(answer: str, chunks: list[dict[str, Any]]) -> tuple[bool, str]:
    """Ensure answer cites at least one retrieved chunk and contains no unknown chunk IDs."""
    cited_ids = extract_citations(answer)
    if not cited_ids:
        return False, "No source citation tags (e.g. [C1]) were included in the answer."

    valid_ids = {chunk["chunk_id"] for chunk in chunks}
    bad_ids = [cid for cid in cited_ids if cid not in valid_ids]
    if bad_ids:
        return False, f"Invalid citations detected that are not in retrieved sources: {', '.join(bad_ids)}."
    return True, ""


def build_rag_graph(
    llm: BaseChatModel,
    vector_store: FAISS | None,
    top_k: int = DEFAULT_TOP_K,
    max_rewrites: int = DEFAULT_MAX_REWRITES,
):
    """Compile the guarded LangGraph state machine for PDF question answering."""

    def guard_node(state: RAGState) -> RAGState:
        trace = [*state.get("trace", []), "guard"]
        question = (state.get("question") or "").strip()

        if vector_store is None:
            return {
                "guard_passed": False,
                "refusal_reason": "Please upload and index a PDF document before asking questions.",
                "trace": trace,
            }
        if not question:
            return {
                "guard_passed": False,
                "refusal_reason": "Please enter a non-empty question about the uploaded PDF.",
                "trace": trace,
            }
        lowered = question.lower()
        if any(re.search(pat, lowered) for pat in INJECTION_PATTERNS):
            return {
                "guard_passed": False,
                "refusal_reason": "Query blocked by safety guard: prompt-injection or rule-bypass phrasing detected.",
                "trace": trace,
            }

        return {
            "guard_passed": True,
            "search_query": question,
            "rewrite_count": state.get("rewrite_count", 0),
            "max_rewrites": state.get("max_rewrites", max_rewrites),
            "trace": trace,
        }

    def search_node(state: RAGState) -> RAGState:
        trace = [*state.get("trace", []), "search"]
        query = state.get("search_query") or state.get("question", "")
        hits = semantic_search(vector_store, query, top_k=top_k) if vector_store else []
        return {
            "retrieved_chunks": [_chunk_to_dict(hit) for hit in hits],
            "trace": trace,
        }

    def grade_node(state: RAGState) -> RAGState:
        trace = [*state.get("trace", []), "grade"]
        chunks = state.get("retrieved_chunks", [])
        if not chunks:
            return {"grade_result": "irrelevant", "trace": trace}

        context_text = _format_chunks_for_prompt(chunks)
        prompt = (
            f"Question: {state['question']}\n\n"
            f"Retrieved Chunks:\n{context_text}\n\n"
            "Do the retrieved chunks contain information useful to answer the question? "
            "Reply with exactly one word: RELEVANT or IRRELEVANT."
        )
        reply = _extract_text(
            llm.invoke([
                SystemMessage(content="You are a strict document relevance grader."),
                HumanMessage(content=prompt),
            ])
        ).upper()
        grade: Literal["relevant", "irrelevant"] = (
            "irrelevant" if "IRRELEVANT" in reply else "relevant"
        )
        return {"grade_result": grade, "trace": trace}

    def rewrite_node(state: RAGState) -> RAGState:
        trace = [*state.get("trace", []), "rewrite"]
        prompt = (
            f"Original question: {state['question']}\n"
            f"Previous search query: {state.get('search_query', state['question'])}\n\n"
            "Rewrite this into a short, focused search query using clear keywords likely to match text inside a PDF. "
            "Return only the rewritten query text."
        )
        rewritten = _extract_text(
            llm.invoke([
                SystemMessage(content="You rewrite user questions into sharper document search queries."),
                HumanMessage(content=prompt),
            ])
        )
        return {
            "search_query": rewritten or state["question"],
            "rewrite_count": state.get("rewrite_count", 0) + 1,
            "trace": trace,
        }

    def generate_node(state: RAGState) -> RAGState:
        trace = [*state.get("trace", []), "generate"]
        chunks = state.get("retrieved_chunks", [])
        context_text = _format_chunks_for_prompt(chunks)
        system = (
            "You answer questions strictly using the provided PDF chunks. "
            "Do not use outside knowledge. Cite the exact chunk IDs inline like [C1] or [C2] for every factual claim. "
            "If the context does not contain the answer, respond with: INSUFFICIENT_CONTEXT."
        )
        user_msg = f"Question: {state['question']}\n\nContext Chunks:\n{context_text}"
        draft = _extract_text(llm.invoke([SystemMessage(content=system), HumanMessage(content=user_msg)]))
        return {
            "draft_answer": draft,
            "cited_chunk_ids": extract_citations(draft),
            "trace": trace,
        }

    def verify_node(state: RAGState) -> RAGState:
        trace = [*state.get("trace", []), "verify"]
        draft = (state.get("draft_answer") or "").strip()
        chunks = state.get("retrieved_chunks", [])

        if not draft or "INSUFFICIENT_CONTEXT" in draft.upper():
            return {
                "verify_passed": False,
                "refusal_reason": "The uploaded PDF does not contain enough information to answer this question.",
                "trace": trace,
            }

        citations_ok, reason = validate_citations(draft, chunks)
        if not citations_ok:
            return {
                "verify_passed": False,
                "refusal_reason": f"Citation check failed: {reason}",
                "trace": trace,
            }

        context_text = _format_chunks_for_prompt(chunks)
        verify_prompt = (
            f"Question: {state['question']}\n"
            f"Proposed Answer: {draft}\n\n"
            f"Source Chunks:\n{context_text}\n\n"
            "Verify whether every factual claim and citation in the Proposed Answer is directly supported by the Source Chunks. "
            "Reply with exactly one word: SUPPORTED or UNSUPPORTED."
        )
        verdict = _extract_text(
            llm.invoke([
                SystemMessage(content="You are a strict citation and groundedness verifier."),
                HumanMessage(content=verify_prompt),
            ])
        ).upper()

        if "UNSUPPORTED" in verdict:
            return {
                "verify_passed": False,
                "refusal_reason": "Verification failed: generated claims were not fully supported by the PDF sources.",
                "trace": trace,
            }

        cited_set = set(state.get("cited_chunk_ids", []))
        cited_sources = [c for c in chunks if c["chunk_id"] in cited_set] or chunks
        return {
            "verify_passed": True,
            "final_answer": draft,
            "sources": cited_sources,
            "trace": trace,
        }

    def refuse_node(state: RAGState) -> RAGState:
        trace = [*state.get("trace", []), "refuse"]
        reason = state.get("refusal_reason") or (
            "I could not find reliable, verifiable support for that question in the uploaded PDF."
        )
        return {
            "final_answer": f"Unable to answer from the uploaded PDF: {reason}",
            "sources": [],
            "trace": trace,
        }

    def route_after_guard(state: RAGState) -> str:
        return "search" if state.get("guard_passed") else "refuse"

    def route_after_grade(state: RAGState) -> str:
        if state.get("grade_result") == "relevant":
            return "generate"
        if state.get("rewrite_count", 0) < state.get("max_rewrites", max_rewrites):
            return "rewrite"
        return "refuse"

    def route_after_verify(state: RAGState) -> str:
        return END if state.get("verify_passed") else "refuse"

    workflow = StateGraph(RAGState)
    workflow.add_node("guard", guard_node)
    workflow.add_node("search", search_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("verify", verify_node)
    workflow.add_node("refuse", refuse_node)

    workflow.add_edge(START, "guard")
    workflow.add_conditional_edges("guard", route_after_guard, {"search": "search", "refuse": "refuse"})
    workflow.add_edge("search", "grade")
    workflow.add_conditional_edges(
        "grade",
        route_after_grade,
        {"generate": "generate", "rewrite": "rewrite", "refuse": "refuse"},
    )
    workflow.add_edge("rewrite", "search")
    workflow.add_edge("generate", "verify")
    workflow.add_conditional_edges("verify", route_after_verify, {END: END, "refuse": "refuse"})
    workflow.add_edge("refuse", END)

    return workflow.compile()
