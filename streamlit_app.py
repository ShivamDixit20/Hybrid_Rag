"""Streamlit Community Cloud entrypoint for the Production Hybrid RAG Assistant.

Run locally:
    uv run streamlit run streamlit_app.py
"""

from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
import sys
import time
from pathlib import Path

# ChromaDB requires sqlite3 >= 3.35.0; Streamlit Cloud's Linux image can ship an older one.
if sys.platform == "linux" and sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except ImportError:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st

from rag_app.config import get_settings
from rag_app.generation.llm import LLMConfigurationError
from rag_app.ingestion.loaders import SUPPORTED_EXTENSIONS
from rag_app.logging_config import configure_logging
from rag_app.schemas import Citation
from rag_app.service import RAGService

STARTER_QUESTIONS = [
    "What is the home office setup stipend and approval process?",
    "How do I troubleshoot error code ERR-401 in the API?",
    "What is the refund window for annual subscriptions?",
    "Summarize the incident response SLA for SEV-1 outages",
]


def _bridge_streamlit_secrets() -> None:
    """Sync top-level Streamlit secrets into os.environ, invalidating cached Settings on change."""
    changed = False
    try:
        secrets = st.secrets
        for key, value in secrets.items():
            if isinstance(value, (str, int, float, bool)):
                str_val = str(value)
                if os.environ.get(key) != str_val:
                    os.environ[key] = str_val
                    changed = True
    except Exception:  # noqa: BLE001 - missing secrets.toml is expected during local runs
        return
    if changed:
        get_settings.cache_clear()


def _check_access_gate(expected_key: str) -> bool:
    """Show a clean password prompt when APP_ACCESS_KEY is configured."""
    if not expected_key:
        return True
    if st.session_state.get("authenticated", False):
        return True

    st.title("🔐 Access Required")
    st.caption("This RAG Assistant is protected. Enter the access key to continue.")
    with st.form("access_gate"):
        entered = st.text_input("Access key", type="password", placeholder="Enter APP_ACCESS_KEY")
        submitted = st.form_submit_button("Unlock", use_container_width=True)
        if submitted:
            if hmac.compare_digest(entered.strip(), expected_key):
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect access key. Please try again.")
    return False


@st.cache_resource(show_spinner="Loading embedding model and vector index…")
def get_rag_service() -> RAGService:
    """Initialize RAGService once per server process and auto-ingest sample docs if empty."""
    settings = get_settings()
    configure_logging(level=settings.log_level, app_env=settings.app_env)
    service = RAGService(settings=settings)
    service.ensure_sample_docs_loaded()
    return service


def _render_citations(citations: list[dict] | list[Citation]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)} retrieved)", expanded=False):
        for raw in citations:
            c = raw if isinstance(raw, dict) else raw.model_dump()
            loc = f"[{c['index']}] **{c['source']}**"
            if c.get("page") is not None:
                loc += f" · p.{c['page']}"
            if c.get("section"):
                loc += f" · § {c['section']}"
            ranks = [f"RRF `{c['score']:.4f}`"]
            if c.get("vector_rank") is not None:
                ranks.append(f"vec `#{c['vector_rank']}`")
            if c.get("bm25_rank") is not None:
                ranks.append(f"bm25 `#{c['bm25_rank']}`")
            st.markdown(f"{loc}  \n{' · '.join(ranks)}")
            st.caption(c["snippet"])
            st.divider()


def _handle_uploads(service: RAGService, uploaded_files) -> None:
    """Auto-index newly uploaded files once per content hash and persist clear feedback."""
    settings = service.settings
    upload_dir = settings.upload_path
    upload_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = settings.max_upload_mb * 1024 * 1024

    processed: set[str] = st.session_state.setdefault("processed_uploads", set())
    feedback: list[tuple[str, str]] = st.session_state.setdefault("upload_feedback", [])

    indexed_sources: list[str] = []
    any_new = False

    for uf in uploaded_files:
        filename = Path(uf.name).name
        data = uf.getvalue()
        digest = hashlib.sha256(data).hexdigest()[:16] if data else "empty"
        upload_key = f"{filename}:{len(data)}:{digest}"
        if upload_key in processed:
            continue

        any_new = True
        processed.add(upload_key)

        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            feedback.append(("error", f"Unsupported file type: {filename}"))
            continue
        if len(data) > max_bytes:
            feedback.append(("error", f"{filename} exceeds {settings.max_upload_mb} MB limit."))
            continue
        if not data:
            feedback.append(("error", f"{filename} is empty."))
            continue

        dest = upload_dir / filename
        dest.write_bytes(data)
        res = service.ingest_path(dest, force=True)
        item = res.results[0] if res.results else None

        if res.files_indexed:
            indexed_sources.append(filename)
            feedback.append(("success", f"Indexed **{filename}** ({res.total_chunks_added} chunks)"))
        elif item and item.status == "failed":
            feedback.append(("error", f"Failed to index **{filename}**: {item.detail}"))
        else:
            detail = (item.detail if item else None) or "No extractable text"
            if "no extractable text" in detail.lower() and suffix == ".pdf":
                detail = "No extractable text found (is this a scanned/image-only PDF?)"
            feedback.append(("warning", f"Skipped **{filename}**: {detail}"))

    if any_new:
        # Keep only the latest 4 status lines so the sidebar stays tidy
        st.session_state["upload_feedback"] = feedback[-4:]
        # Auto-focus the newly uploaded file so questions like "summarize this" hit it directly
        if len(indexed_sources) == 1:
            st.session_state["source_filter_select"] = indexed_sources[0]
        if indexed_sources:
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG Assistant",
        page_icon="📚",
        layout="wide",
    )

    _bridge_streamlit_secrets()
    settings = get_settings()

    if not _check_access_gate(settings.app_access_key.strip() if settings.has_access_key else ""):
        return

    service = get_rag_service()
    readiness = service.readiness()

    # Sidebar: Status, Uploads, Document Management
    with st.sidebar:
        st.title("📚 Hybrid RAG")
        st.caption("Groq · ChromaDB · BM25 · RRF")

        if readiness.ready:
            st.success(
                f"Ready · {readiness.indexed_documents} docs · {readiness.indexed_chunks} chunks"
            )
        elif readiness.vector_store_ok and not readiness.groq_key_configured:
            st.warning("Add `GROQ_API_KEY` in Secrets (or `.env`) to generate answers.")
        else:
            st.error("Vector store unavailable.")

        st.caption(
            f"**LLM:** `{readiness.groq_model}`  \n"
            f"**Embeddings:** `{readiness.embedding_model}`"
        )

        st.divider()
        st.subheader("Upload Documents")
        uploaded = st.file_uploader(
            "PDF, Markdown, or TXT",
            type=["pdf", "md", "markdown", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded:
            with st.spinner("Indexing uploaded files…"):
                _handle_uploads(service, uploaded)

        for level, msg in st.session_state.get("upload_feedback", []):
            if level == "success":
                st.success(msg)
            elif level == "error":
                st.error(msg)
            else:
                st.warning(msg)

        st.divider()
        st.subheader("Knowledge Base")
        docs = service.list_documents()
        source_options = ["All documents"] + [d.source for d in docs]
        if st.session_state.get("source_filter_select") not in source_options:
            st.session_state["source_filter_select"] = "All documents"
        selected_source = st.selectbox(
            "Filter by source",
            source_options,
            key="source_filter_select",
        )
        source_filter = None if selected_source == "All documents" else selected_source

        if not docs:
            st.caption("No documents indexed yet.")
        else:
            for doc in docs:
                col_info, col_del = st.columns([5, 1])
                with col_info:
                    st.markdown(f"**{doc.source}**  \n`{doc.chunk_count}` chunks · {doc.file_type}")
                with col_del:
                    if st.button("✕", key=f"del_{doc.source}", help=f"Delete {doc.source}"):
                        service.delete_document(doc.source)
                        st.rerun()

        st.divider()
        if st.button("Clear chat history", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

        if settings.has_access_key and st.button("Lock app", use_container_width=True):
            st.session_state["authenticated"] = False
            st.rerun()

        st.caption(
            "Note: On Streamlit Cloud's free tier, uploaded files persist for the active "
            "container session; sample docs auto-index on every fresh restart."
        )

    # Main Chat Interface
    st.header("Ask your documents")
    st.caption("Hybrid retrieval (dense vector + BM25 + Reciprocal Rank Fusion) with inline citations.")

    messages: list[dict] = st.session_state.setdefault("messages", [])

    # Starter prompt buttons when chat is empty
    pending_prompt = st.session_state.pop("pending_prompt", None)
    if not messages and not pending_prompt:
        st.markdown("##### Try a question:")
        cols = st.columns(2)
        for idx, question in enumerate(STARTER_QUESTIONS):
            if cols[idx % 2].button(question, key=f"starter_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = question
                st.rerun()

    # Render history
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("telemetry"):
                st.caption(msg["telemetry"])
            if msg.get("citations"):
                _render_citations(msg["citations"])

    prompt = st.chat_input("Ask a question about your indexed documents…") or pending_prompt
    if not prompt:
        return

    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            t_start = time.perf_counter()
            citations, retrieval_ms, token_iter = service.stream_query(
                question=prompt,
                source_filter=source_filter,
            )
            t_gen_start = time.perf_counter()
            answer = st.write_stream(token_iter)
            t_end = time.perf_counter()

            answer_text = str(answer or "").strip()
            if not answer_text:
                answer_text = (
                    "The model returned an empty response. Try asking a more specific question "
                    "or switching `GROQ_MODEL` to `openai/gpt-oss-20b` / `qwen/qwen3.8-27b`."
                )
                st.warning(answer_text)

            gen_ms = round((t_end - t_gen_start) * 1000, 1)
            total_ms = round((t_end - t_start) * 1000, 1)
            telemetry = f"Retrieval: {retrieval_ms}ms · Generation: {gen_ms}ms · Total: {total_ms}ms"
            st.caption(telemetry)

            serialized_citations = [c.model_dump() for c in citations]
            _render_citations(serialized_citations)

            messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "citations": serialized_citations,
                    "telemetry": telemetry,
                }
            )
        except LLMConfigurationError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001 - surface API/runtime errors cleanly in chat UI
            st.error(f"Error generating response: {exc}")


if __name__ == "__main__":
    main()
