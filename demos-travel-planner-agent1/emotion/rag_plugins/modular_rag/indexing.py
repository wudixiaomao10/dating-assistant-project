"""MODULAR-RAG 插件：建库（IngestionPipeline）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.settings import PROJECT_ROOT, settings
from emotion.indexing.loader import candidate_book_paths
from emotion.rag_plugins.modular_rag.bridge import (
    load_modular_settings,
    modular_collection_name,
    modular_rag_root,
)


def discover_pdf_files(books_dir: Path, book_name: str | None = None) -> list[Path]:
    """在书籍目录下发现待摄取的 PDF 文件。"""
    if not books_dir.exists():
        return []

    if book_name:
        book_paths = candidate_book_paths(books_dir, book_name)
        if not book_paths:
            return []
        files: list[Path] = []
        for book_path in book_paths:
            files.extend(sorted(book_path.rglob("*.pdf")))
            files.extend(sorted(book_path.rglob("*.PDF")))
        return sorted(set(files))

    pdf_files = list(books_dir.rglob("*.pdf"))
    pdf_files.extend(books_dir.rglob("*.PDF"))
    return sorted(set(pdf_files))


def build_modular_indexes(book_name: str | None = None) -> dict[str, Any]:
    """使用 MODULAR-RAG IngestionPipeline 构建索引。"""
    collection = modular_collection_name()
    books_dir = settings.emotion_books_dir
    if not books_dir.is_absolute():
        books_dir = (PROJECT_ROOT / books_dir).resolve()

    files = discover_pdf_files(books_dir, book_name)
    if not files:
        return {
            "book_name": book_name or "*",
            "status": "error",
            "error": f"No PDF files found under {books_dir}",
            "collectionName": collection,
            "plugin": "modular_rag",
        }

    if not modular_rag_root().exists():
        return {
            "book_name": book_name or "*",
            "status": "error",
            "error": f"MODULAR-RAG root not found: {modular_rag_root()}",
            "collectionName": collection,
            "plugin": "modular_rag",
        }

    try:
        modular_settings = load_modular_settings()
        from src.core.trace import TraceContext, TraceCollector
        from src.ingestion.pipeline import IngestionPipeline

        pipeline = IngestionPipeline(
            settings=modular_settings,
            collection=collection,
            force=False,
        )

        total_chunks = 0
        total_images = 0
        successes = 0
        failures: list[str] = []
        processed_books = sorted({f.parent.name for f in files})

        collector = TraceCollector()
        for file_path in files:
            trace = TraceContext(trace_type="ingestion")
            trace.metadata["source_path"] = str(file_path)
            trace.metadata["source"] = "dating-assistant"
            result = pipeline.run(str(file_path), trace=trace)
            collector.collect(trace)

            if result.success:
                successes += 1
                total_chunks += result.chunk_count
                total_images += result.image_count
            else:
                failures.append(f"{file_path.name}: {result.error or 'unknown error'}")

        if successes == 0:
            return {
                "book_name": book_name or "*",
                "title": "emotion counseling knowledge base (modular_rag)",
                "collectionName": collection,
                "status": "error",
                "error": "; ".join(failures) if failures else "All files failed to ingest",
                "books": processed_books,
                "plugin": "modular_rag",
            }

        result_body: dict[str, Any] = {
            "book_name": book_name or "*",
            "title": "emotion counseling knowledge base (modular_rag)",
            "collectionName": collection,
            "bookCount": total_chunks,
            "chunkCount": total_chunks,
            "imageCount": total_images,
            "fileCount": successes,
            "books": processed_books,
            "modularRagRoot": str(modular_rag_root()),
            "plugin": "modular_rag",
        }
        if failures:
            result_body["status"] = "partial"
            result_body["warnings"] = failures
        return result_body

    except Exception as exc:
        return {
            "book_name": book_name or "*",
            "title": "emotion counseling knowledge base (modular_rag)",
            "collectionName": collection,
            "status": "error",
            "error": str(exc),
            "plugin": "modular_rag",
        }
