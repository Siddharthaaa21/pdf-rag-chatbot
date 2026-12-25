# AI PDF Chatbot with Guarded LangGraph RAG

A clean, modular Python application that lets users upload a PDF document, index its contents using embeddings and FAISS semantic search, and ask grounded questions with explicit source citations.

Supports **OpenAI (`gpt-4o-mini` + `text-embedding-3-small`)** and **Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001`)** out of the box via a simple **Streamlit** UI.

- **Demo Recording:** [assets/demo.webm](assets/demo.webm) (shows PDF upload, FAISS indexing, grounded Q&A with `[C#]` source citations, and `rewrite → refuse` on out-of-scope questions)

## LangGraph Workflow

```
guard → search → grade → generate → verify → END
  │       ↑        │         │
  │       └ rewrite┤         └──→ refuse (verify refuses unsupported answers or bad citations)
  └──→ refuse ←────┘
```

- **`guard`**: Checks that a PDF is indexed, rejects empty inputs, and blocks prompt-injection / instruction-bypass phrasing.
- **`search`**: Queries the **FAISS** vector store for the top-k matching PDF chunks (`chunk_id`, `page`, `source`).
- **`grade`**: Verifies retrieved chunks are relevant to the question. If not, **`rewrite`** reformulates the query and re-searches (up to `max_rewrites`), or routes to **`refuse`**.
- **`generate`**: Synthesizes an answer strictly from retrieved chunks with inline `[C#]` citations.
- **`verify`**: Deterministically validates every cited `[C#]` exists in retrieved sources and verifies claim groundedness before ending; otherwise routes to **`refuse`**.

## Quick Setup

1. **Clone and enter the repository**
   ```bash
   git clone https://github.com/Siddharthaaa21/pdf-rag-chatbot.git
   cd pdf-rag-chatbot
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure API key** (choose OpenAI or Gemini, or paste directly in the Streamlit sidebar)
   ```bash
   cp .env.example .env
   # Add OPENAI_API_KEY=... or GEMINI_API_KEY=...
   ```

4. **Run locally**
   ```bash
   streamlit run app.py
   ```

5. **Run unit tests**
   ```bash
   pytest -v
   ```

## Project Structure

```
pdf-rag-chatbot/
├── app.py                        # Streamlit UI with PDF upload, provider selector & source viewer
├── src/
│   ├── config.py                 # Provider presets & chunking defaults
│   ├── providers.py              # OpenAI & Gemini LLM/Embeddings factories
│   ├── pdf_loader.py             # pypdf extraction + overlapping chunk splitter
│   ├── vector_store.py           # FAISS index build & semantic search
│   └── graph.py                  # Guarded LangGraph RAG state machine
├── sample_docs/
│   ├── generate_sample_pdf.py    # Generates sample multi-page PDF
│   └── company_handbook.pdf      # Built-in sample PDF for quick testing
├── tests/
│   └── test_pipeline.py          # Offline pytest suite covering all graph branches
├── requirements.txt
└── .env.example
```
