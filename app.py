"""Streamlit UI for uploading a PDF and asking grounded questions via LangGraph RAG."""

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_TOP_K, PROVIDER_PRESETS
from src.graph import build_rag_graph
from src.pdf_loader import EmptyPDFError, load_and_chunk_pdf
from src.providers import build_clients
from src.vector_store import build_vector_store

load_dotenv()

SAMPLE_PDF_PATH = Path(__file__).parent / "sample_docs" / "company_handbook.pdf"

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")
st.title("📄 AI PDF Chatbot (LangGraph RAG)")
st.caption(
    "Upload a PDF, index chunks in FAISS, and ask grounded questions with source citations "
    "(`guard → search → grade → generate → verify`)."
)


def init_session_state() -> None:
    """Initialize Streamlit session state keys once per session."""
    defaults = {
        "vector_store": None,
        "indexed_filename": None,
        "page_count": 0,
        "chunk_count": 0,
        "messages": [],
        "active_provider": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def index_pdf_bytes(pdf_bytes: bytes, filename: str, provider: str, api_key: str, chunk_size: int, overlap: int) -> None:
    """Parse, chunk, embed, and store a PDF in session state."""
    _, embeddings = build_clients(provider, api_key=api_key)
    page_count, chunks = load_and_chunk_pdf(
        pdf_bytes,
        filename=filename,
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    vector_store = build_vector_store(chunks, embeddings)
    st.session_state.vector_store = vector_store
    st.session_state.indexed_filename = filename
    st.session_state.page_count = page_count
    st.session_state.chunk_count = len(chunks)
    st.session_state.active_provider = provider
    st.session_state.messages = []


init_session_state()

with st.sidebar:
    st.header("Configuration")
    provider = st.selectbox(
        "LLM & Embeddings Provider",
        options=["openai", "gemini"],
        format_func=lambda p: PROVIDER_PRESETS[p].label,
    )
    preset = PROVIDER_PRESETS[provider]
    api_key = st.text_input(
        f"{preset.label} API Key",
        type="password",
        help=f"Optional if {preset.env_var} is set in .env or environment.",
    )

    with st.expander("Retrieval Settings", expanded=False):
        chunk_size = st.slider("Chunk Size (chars)", 400, 1500, DEFAULT_CHUNK_SIZE, 100)
        chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 400, DEFAULT_CHUNK_OVERLAP, 50)
        top_k = st.slider("Top-K Chunks", 2, 8, DEFAULT_TOP_K, 1)

    st.divider()
    st.subheader("1. Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None and st.button("Process & Index PDF", type="primary", use_container_width=True):
        try:
            with st.spinner("Extracting text, chunking, and building FAISS index..."):
                index_pdf_bytes(
                    uploaded_file.getvalue(),
                    uploaded_file.name,
                    provider,
                    api_key,
                    chunk_size,
                    chunk_overlap,
                )
            st.success(
                f"Indexed **{st.session_state.indexed_filename}** "
                f"({st.session_state.page_count} pages, {st.session_state.chunk_count} chunks)."
            )
        except (EmptyPDFError, ValueError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Failed to process PDF: {exc}")

    if SAMPLE_PDF_PATH.exists() and st.button("Load Sample Handbook PDF", use_container_width=True):
        try:
            with st.spinner("Indexing sample handbook PDF..."):
                index_pdf_bytes(
                    SAMPLE_PDF_PATH.read_bytes(),
                    SAMPLE_PDF_PATH.name,
                    provider,
                    api_key,
                    chunk_size,
                    chunk_overlap,
                )
            st.success(
                f"Loaded **{st.session_state.indexed_filename}** "
                f"({st.session_state.page_count} pages, {st.session_state.chunk_count} chunks)."
            )
        except Exception as exc:
            st.error(f"Failed to load sample PDF: {exc}")

    if st.session_state.indexed_filename:
        st.info(
            f"Active PDF: **{st.session_state.indexed_filename}**\n\n"
            f"Pages: `{st.session_state.page_count}` | Chunks: `{st.session_state.chunk_count}`"
        )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace"):
            st.caption(f"Graph Path: `{' → '.join(msg['trace'])}`")
        if msg.get("sources"):
            with st.expander(f"View Source Text ({len(msg['sources'])} chunks used)"):
                for src in msg["sources"]:
                    st.markdown(f"**[{src['chunk_id']}] Page {src['page']}** (`{src['source']}`)")
                    st.text(src["content"])

prompt = st.chat_input("Ask a question about your uploaded PDF...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            reply = "Please upload and index a PDF in the sidebar before asking questions."
            st.warning(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        elif st.session_state.active_provider and st.session_state.active_provider != provider:
            reply = (
                f"The active PDF was indexed with **{st.session_state.active_provider}**. "
                "Please re-index the PDF with your selected provider or switch the provider back."
            )
            st.warning(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            try:
                with st.spinner("Running LangGraph RAG pipeline..."):
                    llm, _ = build_clients(provider, api_key=api_key)
                    graph = build_rag_graph(llm=llm, vector_store=st.session_state.vector_store, top_k=top_k)
                    result = graph.invoke({"question": prompt})

                answer = result.get("final_answer", "No response generated.")
                trace = result.get("trace", [])
                sources = result.get("sources", [])

                st.markdown(answer)
                if trace:
                    st.caption(f"Graph Path: `{' → '.join(trace)}`")
                if sources:
                    with st.expander(f"View Source Text ({len(sources)} chunks used)", expanded=True):
                        for src in sources:
                            st.markdown(f"**[{src['chunk_id']}] Page {src['page']}** (`{src['source']}`)")
                            st.text(src["content"])

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "trace": trace,
                        "sources": sources,
                    }
                )
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")
