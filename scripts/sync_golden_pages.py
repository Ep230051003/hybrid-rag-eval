import json
from pathlib import Path

from src.db import get_connection

GOLDEN_PATH = Path("eval/golden_set.json")


def find_matching_pages(doc_name: str, phrases: list[str]) -> list[int]:
    """Return sorted 1-indexed pages in doc_name matching all phrases (falling back to primary phrase)."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            # First try matching ALL evidence phrases on the same page
            conditions = " AND ".join(["content ILIKE %s"] * len(phrases))
            params = [doc_name, *[f"%{p}%" for p in phrases]]
            cur.execute(
                f"""
                SELECT DISTINCT page_number
                FROM document_chunks
                WHERE doc_name = %s AND ({conditions})
                ORDER BY page_number ASC;
                """,
                params,
            )
            pages = [int(r["page_number"]) for r in cur.fetchall()]
            if pages:
                return pages

            # Fallback: match the first (most specific) phrase
            cur.execute(
                """
                SELECT DISTINCT page_number
                FROM document_chunks
                WHERE doc_name = %s AND content ILIKE %s
                ORDER BY page_number ASC;
                """,
                (doc_name, f"%{phrases[0]}%"),
            )
            return [int(r["page_number"]) for r in cur.fetchall()]


def count_corpus_hits(phrases: list[str]) -> int:
    with get_connection() as conn:
        with conn.cursor() as cur:
            conditions = " AND ".join(["content ILIKE %s"] * len(phrases))
            cur.execute(
                f"SELECT COUNT(*) AS n FROM document_chunks WHERE {conditions};",
                [f"%{p}%" for p in phrases],
            )
            return int(cur.fetchone()["n"])


def main() -> None:
    items = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    warnings = 0

    for item in items:
        if item["unanswerable"]:
            hits = count_corpus_hits(item["evidence_phrases"])
            status = "OK  " if hits == 0 else "WARN"
            if hits > 0:
                warnings += 1
            print(f"[{status}] {item['id']} (unanswerable) | corpus hits={hits}")
            item["expected_pages"] = []
            continue

        pages = find_matching_pages(item["expected_doc"], item["evidence_phrases"])
        if not pages:
            warnings += 1
            print(f"[WARN] {item['id']} | NO PAGES FOUND in {item['expected_doc']} for {item['evidence_phrases']}")
        else:
            item["expected_pages"] = pages
            print(f"[OK  ] {item['id']} ({item['category']:10s}) | {item['expected_doc']:30s} | pages={pages[:8]}")

    GOLDEN_PATH.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    print(f"\nUpdated {GOLDEN_PATH} ({len(items)} items, {warnings} warnings).")


if __name__ == "__main__":
    main()