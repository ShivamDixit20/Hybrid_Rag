"""Command-line interface for ingestion, querying, and index management."""

import argparse
import json
import sys

from rag_app.config import get_settings
from rag_app.logging_config import configure_logging
from rag_app.service import RAGService


def _cmd_ingest(args: argparse.Namespace) -> int:
    service = RAGService()
    res = service.ingest_path(args.path, force=args.force)
    print(
        f"Processed {res.files_processed} file(s): "
        f"{res.files_indexed} indexed/updated, "
        f"{res.files_skipped} skipped, "
        f"{res.files_failed} failed "
        f"({res.total_chunks_added} chunks added)."
    )
    for item in res.results:
        extra = f" ({item.chunks} chunks)" if item.chunks else (f" - {item.detail}" if item.detail else "")
        print(f"  [{item.status.upper()}] {item.source}{extra}")
    return 1 if res.files_failed else 0


def _cmd_query(args: argparse.Namespace) -> int:
    service = RAGService()
    if args.retrieve_only:
        chunks = service.retrieve(args.question, top_k=args.top_k, source_filter=args.source)
        for idx, c in enumerate(chunks, start=1):
            print(
                f"[{idx}] {c.metadata.get('source')} "
                f"(rrf={c.score}, vec_rank={c.vector_rank}, bm25_rank={c.bm25_rank})"
            )
            print(f"    {c.text[:220].replace(chr(10), ' ')}...\n")
        return 0

    res = service.query(args.question, top_k=args.top_k, source_filter=args.source)
    print("\n=== Answer ===")
    print(res.answer)
    print("\n=== Sources ===")
    for c in res.citations:
        loc = c.source
        if c.page is not None:
            loc += f" (p.{c.page})"
        if c.section:
            loc += f" § {c.section}"
        print(f"[{c.index}] {loc} | score={c.score:.4f} (vec={c.vector_rank}, bm25={c.bm25_rank})")
    print(
        f"\nLatency: retrieval={res.latency.retrieval_ms}ms | "
        f"generation={res.latency.generation_ms}ms | total={res.latency.total_ms}ms"
    )
    return 0


def _cmd_list(_args: argparse.Namespace) -> int:
    service = RAGService()
    docs = service.list_documents()
    if not docs:
        print("No documents indexed yet. Run: uv run rag-cli ingest data/sample_docs")
        return 0
    for d in docs:
        print(f"- {d.source} ({d.chunk_count} chunks, {d.file_type}, hash={d.doc_hash[:10]}...)")
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    service = RAGService()
    res = service.delete_document(args.source)
    print(f"Deleted {res.chunks_deleted} chunk(s) for '{res.source}'.")
    return 0


def _cmd_status(_args: argparse.Namespace) -> int:
    service = RAGService()
    print(json.dumps(service.readiness().model_dump(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-cli", description="Production RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a file or directory into ChromaDB")
    p_ingest.add_argument("path", nargs="?", default="data/sample_docs")
    p_ingest.add_argument("--force", action="store_true", help="Re-index unchanged files")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_query = sub.add_parser("query", help="Ask a question against indexed documents")
    p_query.add_argument("question")
    p_query.add_argument("--top-k", type=int, default=None)
    p_query.add_argument("--source", type=str, default=None, help="Filter by filename")
    p_query.add_argument(
        "--retrieve-only",
        action="store_true",
        help="Show retrieved chunks without calling Groq",
    )
    p_query.set_defaults(func=_cmd_query)

    p_list = sub.add_parser("list-docs", help="List indexed documents")
    p_list.set_defaults(func=_cmd_list)

    p_del = sub.add_parser("delete-doc", help="Remove a document by source filename")
    p_del.add_argument("source")
    p_del.set_defaults(func=_cmd_delete)

    p_status = sub.add_parser("status", help="Show index and Groq readiness status")
    p_status.set_defaults(func=_cmd_status)

    return parser


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, app_env=settings.app_env)
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
