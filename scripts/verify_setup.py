from pathlib import Path
import pymupdf  # PyMuPDF
from src.db import get_connection


def verify_database() -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';")
            ext = cur.fetchone()
            assert ext is not None, "pgvector extension is not installed!"
            print(f"[OK] pgvector version: {ext['extversion']}")

            cur.execute(
                """
                SELECT indexname, indexdef
                FROM pg_indexes
                WHERE tablename = 'document_chunks'
                ORDER BY indexname;
                """
            )
            indexes = cur.fetchall()
            print(f"[OK] Found {len(indexes)} indexes on document_chunks:")
            for idx in indexes:
                print(f"     - {idx['indexname']}")


def verify_corpus() -> None:
    pdfs = sorted(Path("data/raw").glob("*.pdf"))
    assert len(pdfs) >= 5, f"Expected 5-8 PDFs in data/raw/, found {len(pdfs)}"
    total_pages = 0
    print(f"[OK] Found {len(pdfs)} PDFs in data/raw/:")
    for pdf in pdfs:
        with pymupdf.open(pdf) as doc:
            pages = len(doc)
            total_pages += pages
            sample_chars = len(doc[0].get_text("text").strip())
            print(f"     - {pdf.name:32s} | {pages:3d} pages | p.1 text: {sample_chars} chars")
    print(f"[OK] Total corpus size: {total_pages} pages")


if __name__ == "__main__":
    verify_database()
    verify_corpus()