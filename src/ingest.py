import argparse
from pathlib import Path
import time

from src.chunker import ChunkConfig, DocumentChunk, PRESET_CONFIGS, extract_pdf_chunks
from src.db import get_connection
from src.embeddings import GeminiEmbedder

UPSERT_SQL = """
INSERT INTO document_chunks (
    doc_name,
    page_number,
    chunk_index,
    chunk_config,
    content,
    token_count,
    embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (doc_name, page_number, chunk_index, chunk_config)
DO UPDATE SET
    content = EXCLUDED.content,
    token_count = EXCLUDED.token_count,
    embedding = EXCLUDED.embedding,
    created_at = NOW();
"""


def get_existing_docs(chunk_config: str) -> set[str]:
    """Return doc_names already committed for a given chunk_config."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT doc_name FROM document_chunks WHERE chunk_config = %s;",
                (chunk_config,),
            )
            return {row["doc_name"] for row in cur.fetchall()}


def upsert_chunks(
    chunks: list[DocumentChunk],
    vectors: list,
    replace_doc_config: bool = True,
) -> int:
    """Atomically store all chunks + vectors for one (doc_name, chunk_config) pair."""
    if not chunks:
        return 0
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have identical lengths")

    rows = [
        (
            c.doc_name,
            c.page_number,
            c.chunk_index,
            c.chunk_config,
            c.content,
            c.token_count,
            vec,
        )
        for c, vec in zip(chunks, vectors)
    ]

    doc_name = chunks[0].doc_name
    chunk_config = chunks[0].chunk_config

    with get_connection() as conn:
        with conn.cursor() as cur:
            if replace_doc_config:
                cur.execute(
                    "DELETE FROM document_chunks WHERE doc_name = %s AND chunk_config = %s;",
                    (doc_name, chunk_config),
                )
            cur.executemany(UPSERT_SQL, rows)

    return len(rows)


def ingest_corpus(
    data_dir: Path,
    config: ChunkConfig,
    batch_size: int = 20,
    max_tpm: int = 24_000,
    force: bool = False,
    dry_run: bool = False,
) -> None:
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {data_dir.resolve()}")

    embedder = None if dry_run else GeminiEmbedder(max_tpm=max_tpm)
    existing_docs = set() if (dry_run or force) else get_existing_docs(config.name)

    print(
        f"\n=== Ingesting config '{config.name}' "
        f"(size={config.chunk_size_chars} chars, overlap={config.overlap_chars} chars) ==="
    )
    t_all = time.perf_counter()
    total_chunks = 0

    for pdf in pdfs:
        if not dry_run and pdf.name in existing_docs:
            print(f"  [SKIP] {pdf.name:30s} | already in DB for {config.name}")
            continue

        t_pdf = time.perf_counter()
        chunks, total_pages = extract_pdf_chunks(pdf, config)
        pages_with_text = len({c.page_number for c in chunks})

        if dry_run:
            elapsed = time.perf_counter() - t_pdf
            print(
                f"  [DRY ] {pdf.name:30s} | {pages_with_text:3d}/{total_pages:3d} pages "
                f"| {len(chunks):4d} chunks | {elapsed:5.2f}s"
            )
            total_chunks += len(chunks)
            continue

        assert embedder is not None
        vectors = embedder.embed_documents(
            [c.content for c in chunks],
            batch_size=batch_size,
        )
        stored = upsert_chunks(chunks, vectors, replace_doc_config=True)
        elapsed = time.perf_counter() - t_pdf
        total_chunks += stored
        print(
            f"  [OK  ] {pdf.name:30s} | {pages_with_text:3d}/{total_pages:3d} pages "
            f"| {stored:4d} chunks | {elapsed:5.2f}s"
        )

    if not dry_run:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("ANALYZE document_chunks;")

    total_elapsed = time.perf_counter() - t_all
    mode = "DRY RUN" if dry_run else "STORED"
    print(f"=== [{mode}] {config.name}: {total_chunks} new chunks in {total_elapsed:.1f}s ===")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PDF corpus into pgvector.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing source PDF files.",
    )
    parser.add_argument(
        "--config",
        choices=list(PRESET_CONFIGS.keys()),
        default="size512_overlap64",
        help="Chunking configuration preset to ingest.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Ingest ALL preset chunking configs (for chunk-size benchmarking).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Number of chunks per Gemini embed_content API call.",
    )
    parser.add_argument(
        "--tpm",
        type=int,
        default=24_000,
        help="Estimated tokens-per-minute budget (set 0 to disable pacing on paid tiers).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest PDFs even if they already exist in PostgreSQL.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run PDF extraction & chunking only (no API calls or DB writes).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = list(PRESET_CONFIGS.values()) if args.all else [PRESET_CONFIGS[args.config]]
    for cfg in configs:
        ingest_corpus(
            data_dir=args.data_dir,
            config=cfg,
            batch_size=args.batch_size,
            max_tpm=args.tpm,
            force=args.force,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()