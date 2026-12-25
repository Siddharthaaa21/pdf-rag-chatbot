"""PDF text extraction and overlapping chunk creation."""

from io import BytesIO
from typing import BinaryIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE


class EmptyPDFError(ValueError):
    """Raised when an uploaded PDF contains no extractable text."""


def extract_pdf_pages(file_obj: BinaryIO | bytes, filename: str = "document.pdf") -> list[Document]:
    """Extract non-empty text page-by-page from a PDF byte stream or file-like object."""
    stream = BytesIO(file_obj) if isinstance(file_obj, (bytes, bytearray)) else file_obj
    reader = PdfReader(stream)

    pages: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "page": page_num},
                )
            )

    if not pages:
        raise EmptyPDFError(
            f"No selectable text was found in '{filename}'. "
            "If this is a scanned image PDF, run OCR before uploading."
        )
    return pages


def chunk_documents(
    pages: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split extracted PDF pages into overlapping chunks with deterministic chunk IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = f"C{idx}"
    return chunks


def load_and_chunk_pdf(
    file_obj: BinaryIO | bytes,
    filename: str = "document.pdf",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[int, list[Document]]:
    """Extract PDF pages and return (non_empty_page_count, chunked_documents)."""
    pages = extract_pdf_pages(file_obj, filename=filename)
    chunks = chunk_documents(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return len(pages), chunks
