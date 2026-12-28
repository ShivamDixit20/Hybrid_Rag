# Production-Ready Hybrid RAG Assistant

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hybridrag-7ggbjjblv2wat6wnkcgppv.streamlit.app/)

**Live Demo:** [https://hybridrag-7ggbjjblv2wat6wnkcgppv.streamlit.app/](https://hybridrag-7ggbjjblv2wat6wnkcgppv.streamlit.app/)

A clean, production-structured Retrieval-Augmented Generation (RAG) app built with:

- **LLM**: [Groq API](https://console.groq.com/keys) (`openai/gpt-oss-120b` default, streaming SSE, retry/backoff)
- **Embeddings**: Local ONNX (`BAAI/bge-small-en-v1.5` via `fastembed` — fast on Apple Silicon, no PyTorch needed)
- **Vector Store**: **ChromaDB** (persistent local SQLite-backed, cosine similarity)
- **Hybrid Retrieval**: Dense Vector Search + **BM25** lexical search fused with **Reciprocal Rank Fusion (RRF)**
- **Backend**: **FastAPI** with `/health`, `/ready`, document upload/delete, sync & streaming query endpoints, request ID middleware, and structured logs
- **Frontend**: Clean zero-build Web Chat UI with streaming answers, inline citations, source drawer, and drag-and-drop file upload
- **CLI & Eval**: `rag-cli` for ingestion/querying + retrieval evaluation harness (`Hit@K`, `MRR`) + `pytest` suite

## Quick Start

### 1. Install dependencies
```bash
uv sync --python 3.13 --extra dev
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_...
```

### 3. Ingest the sample documents
```bash
uv run rag-cli ingest data/sample_docs
```

### 4. Start the API + Web UI
```bash
uv run uvicorn rag_app.api.main:app --reload --port 8000
```
Open **http://127.0.0.1:8000** in your browser!
Swagger API docs are at **http://127.0.0.1:8000/docs**.

## CLI Commands

```bash
uv run rag-cli status                                 # Check ChromaDB & Groq readiness
uv run rag-cli ingest data/sample_docs                # Idempotent ingest (SHA-256 dedup)
uv run rag-cli ingest path/to/file.pdf --force        # Force re-index
uv run rag-cli list-docs                              # List indexed sources
uv run rag-cli query "What is the refund window?"     # Full RAG query with citations
uv run rag-cli query "ERR-401" --retrieve-only        # Inspect hybrid retrieval without LLM
uv run rag-cli delete-doc acme_handbook.md            # Remove a document and its chunks
```

## Architecture

```
PDF / MD / TXT
     │
     ▼
Loaders & SHA-256 Hash ──► Recursive Section-Aware Chunker ──► Deterministic IDs
                                                                      │
                                       ┌──────────────────────────────┴──────────────┐
                                       ▼                                             ▼
                        Local FastEmbed (ONNX)                             In-Memory BM25 Index
                                       │                                             │
                                       ▼                                             │
                        ChromaDB (Persistent Cosine)                                 │
                                       │                                             │
                                       └──────────────► Reciprocal Rank Fusion ◄─────┘
                                                               │
                                                               ▼
                                             Top-K Context + Grounded System Prompt
                                                               │
                                                               ▼
                                                  Groq API (Streaming SSE)
                                                               │
                                                               ▼
                                            Answer with [1], [2] Citations + Latency
```

## Deploy to Streamlit Community Cloud (Free)

1. Push this repo to GitHub (`.env` and `.streamlit/secrets.toml` are already gitignored).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Select your repository, branch `main`, and main file **`streamlit_app.py`**.
4. Open **Advanced settings** and set Python version to **3.12** (or **3.13**).
5. Click **Secrets** and paste (see [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)):
   ```toml
   GROQ_API_KEY = "gsk_your_actual_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   # Optional: set a shared password to lock your public link
   APP_ACCESS_KEY = ""
   AUTO_INGEST_SAMPLE_DOCS = "true"
   ```
6. Click **Deploy!** On first boot, the app downloads the local ONNX embedding model (~67 MB) and auto-indexes `data/sample_docs`.

## Evaluation & Tests

```bash
# Run unit & API tests
uv run pytest

# Run retrieval evaluation (no Groq API key required)
uv run python eval/run_eval.py

# Lint check
uv run ruff check src tests eval
```
