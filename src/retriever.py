import argparse
from dataclasses import dataclass
import time
from typing import Literal

import numpy as np

from src.config import get_settings
from src.db import get_connection
from src.embeddings import GeminiEmbedder

RetrievalMode = Literal["vector_only", "keyword_only", "hybrid_rrf"]
VALID_MODES: tuple[RetrievalMode, ...] = ("vector_only", "keyword_only", "hybrid_rrf")


@dataclass(frozen=True)
class RetrievedChunk:
    id: int
    doc_name: str
    page_number: int
    chunk_index: int
    chunk_config: str
    content: str
    token_count: int | None
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None
    vector_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float | None = None

    @property
    def citation(self) -> str:
        return f"[{self.doc_name}, p. {self.page_number}]"


@dataclass(frozen=True)
class RetrievalResponse:
    query: str
    mode: RetrievalMode
    chunk_config: str
    results: list[RetrievedChunk]
    latency_ms: float
    embed_ms: float
    db_ms: float


def compute_rrf_score(
    vector_rank: int | None,
    keyword_rank: int | None,
    k: int = 60,
) -> float:
    """Analytical RRF formula matching the PostgreSQL hybrid_rrf query."""
    score = 0.0
    if vector_rank is not None:
        score += 1.0 / (k + vector_rank)
    if keyword_rank is not None:
        score += 1.0 / (k + keyword_rank)
    return score


VECTOR_ONLY_SQL = """
WITH vector_ranked AS (
    SELECT
        id,
        (1.0 - (embedding <=> %(query_embedding)s))::double precision AS vector_score,
        ROW_NUMBER() OVER (
            ORDER BY embedding <=> %(query_embedding)s ASC, id ASC
        ) AS vector_rank
    FROM document_chunks
    WHERE chunk_config = %(chunk_config)s
    ORDER BY embedding <=> %(query_embedding)s ASC, id ASC
    LIMIT %(top_k)s
)
SELECT
    c.id,
    c.doc_name,
    c.page_number,
    c.chunk_index,
    c.chunk_config,
    c.content,
    c.token_count,
    v.vector_score AS score,
    v.vector_rank,
    NULL::bigint AS keyword_rank,
    v.vector_score,
    NULL::double precision AS keyword_score,
    NULL::double precision AS rrf_score
FROM vector_ranked v
JOIN document_chunks c ON c.id = v.id
ORDER BY v.vector_rank ASC;
"""


KEYWORD_ONLY_SQL = """
WITH query_terms AS (
    SELECT
        to_tsquery(
            'english',
            replace(plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | ')
        ) AS or_q,
        tsvector_to_array(to_tsvector('english', %(query_text)s)) AS lexemes
),
keyword_scored AS (
    SELECT
        c.id,
        (
            2.0 * (
                (
                    SELECT COUNT(*)::double precision
                    FROM unnest(q.lexemes) AS ql
                    WHERE ql = ANY(tsvector_to_array(c.tsv))
                ) / GREATEST(cardinality(q.lexemes), 1)
            ) + ts_rank_cd(c.tsv, q.or_q, 33)::double precision
        ) AS keyword_score
    FROM document_chunks c
    CROSS JOIN query_terms q
    WHERE c.chunk_config = %(chunk_config)s
      AND cardinality(q.lexemes) > 0
      AND c.tsv @@ q.or_q
),
keyword_ranked AS (
    SELECT
        id,
        keyword_score,
        ROW_NUMBER() OVER (ORDER BY keyword_score DESC, id ASC) AS keyword_rank
    FROM keyword_scored
    ORDER BY keyword_score DESC, id ASC
    LIMIT %(top_k)s
)
SELECT
    c.id,
    c.doc_name,
    c.page_number,
    c.chunk_index,
    c.chunk_config,
    c.content,
    c.token_count,
    k.keyword_score AS score,
    NULL::bigint AS vector_rank,
    k.keyword_rank,
    NULL::double precision AS vector_score,
    k.keyword_score,
    NULL::double precision AS rrf_score
FROM keyword_ranked k
JOIN document_chunks c ON c.id = k.id
ORDER BY k.keyword_rank ASC;
"""


HYBRID_RRF_SQL = """
WITH query_terms AS (
    SELECT
        to_tsquery(
            'english',
            replace(plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | ')
        ) AS or_q,
        tsvector_to_array(to_tsvector('english', %(query_text)s)) AS lexemes
),
vector_ranked AS (
    SELECT
        id,
        (1.0 - (embedding <=> %(query_embedding)s))::double precision AS vector_score,
        ROW_NUMBER() OVER (
            ORDER BY embedding <=> %(query_embedding)s ASC, id ASC
        ) AS vector_rank
    FROM document_chunks
    WHERE chunk_config = %(chunk_config)s
    ORDER BY embedding <=> %(query_embedding)s ASC, id ASC
    LIMIT %(candidate_k)s
),
keyword_scored AS (
    SELECT
        c.id,
        (
            2.0 * (
                (
                    SELECT COUNT(*)::double precision
                    FROM unnest(q.lexemes) AS ql
                    WHERE ql = ANY(tsvector_to_array(c.tsv))
                ) / GREATEST(cardinality(q.lexemes), 1)
            ) + ts_rank_cd(c.tsv, q.or_q, 33)::double precision
        ) AS keyword_score
    FROM document_chunks c
    CROSS JOIN query_terms q
    WHERE c.chunk_config = %(chunk_config)s
      AND cardinality(q.lexemes) > 0
      AND c.tsv @@ q.or_q
),
keyword_ranked AS (
    SELECT
        id,
        keyword_score,
        ROW_NUMBER() OVER (ORDER BY keyword_score DESC, id ASC) AS keyword_rank
    FROM keyword_scored
    ORDER BY keyword_score DESC, id ASC
    LIMIT %(candidate_k)s
),
fused AS (
    SELECT
        COALESCE(v.id, k.id) AS id,
        v.vector_rank,
        k.keyword_rank,
        v.vector_score,
        k.keyword_score,
        (
            COALESCE(1.0 / (%(rrf_k)s + v.vector_rank), 0.0)
            + COALESCE(1.0 / (%(rrf_k)s + k.keyword_rank), 0.0)
        )::double precision AS rrf_score
    FROM vector_ranked v
    FULL OUTER JOIN keyword_ranked k ON v.id = k.id
)
SELECT
    c.id,
    c.doc_name,
    c.page_number,
    c.chunk_index,
    c.chunk_config,
    c.content,
    c.token_count,
    f.rrf_score AS score,
    f.vector_rank,
    f.keyword_rank,
    f.vector_score,
    f.keyword_score,
    f.rrf_score
FROM fused f
JOIN document_chunks c ON c.id = f.id
ORDER BY f.rrf_score DESC, COALESCE(f.vector_rank, 999999) ASC, c.id ASC
LIMIT %(top_k)s;
"""


class HybridRetriever:
    """Three-mode PostgreSQL + pgvector retriever (vector_only, keyword_only, hybrid_rrf)."""

    def __init__(
        self,
        embedder: GeminiEmbedder | None = None,
        rrf_k: int | None = None,
        candidate_k: int = 20,
    ) -> None:
        settings = get_settings()
        self._embedder = embedder
        self.rrf_k = rrf_k if rrf_k is not None else settings.rrf_k
        self.candidate_k = candidate_k
        self.default_chunk_config = settings.default_chunk_config

    def _get_embedder(self) -> GeminiEmbedder:
        if self._embedder is None:
            self._embedder = GeminiEmbedder()
        return self._embedder

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rrf",
        top_k: int = 5,
        chunk_config: str | None = None,
        query_embedding: np.ndarray | None = None,
    ) -> RetrievalResponse:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Choose from {VALID_MODES}.")
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query text cannot be empty.")

        active_config = chunk_config or self.default_chunk_config
        t_start = time.perf_counter()

        embed_ms = 0.0
        vec: np.ndarray | None = query_embedding
        if mode in ("vector_only", "hybrid_rrf") and vec is None:
            t_emb = time.perf_counter()
            vec = self._get_embedder().embed_query(cleaned_query)
            embed_ms = (time.perf_counter() - t_emb) * 1000.0

        t_db = time.perf_counter()
        with get_connection() as conn:
            with conn.cursor() as cur:
                if mode in ("vector_only", "hybrid_rrf"):
                    cur.execute("SET LOCAL hnsw.iterative_scan = 'strict_order';")

                if mode == "vector_only":
                    cur.execute(
                        VECTOR_ONLY_SQL,
                        {
                            "query_embedding": vec,
                            "chunk_config": active_config,
                            "top_k": top_k,
                        },
                    )
                elif mode == "keyword_only":
                    cur.execute(
                        KEYWORD_ONLY_SQL,
                        {
                            "query_text": cleaned_query,
                            "chunk_config": active_config,
                            "top_k": top_k,
                        },
                    )
                else:
                    cur.execute(
                        HYBRID_RRF_SQL,
                        {
                            "query_text": cleaned_query,
                            "query_embedding": vec,
                            "chunk_config": active_config,
                            "candidate_k": max(self.candidate_k, top_k),
                            "rrf_k": self.rrf_k,
                            "top_k": top_k,
                        },
                    )
                rows = cur.fetchall()
        db_ms = (time.perf_counter() - t_db) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        results = [
            RetrievedChunk(
                id=row["id"],
                doc_name=row["doc_name"],
                page_number=row["page_number"],
                chunk_index=row["chunk_index"],
                chunk_config=row["chunk_config"],
                content=row["content"],
                token_count=row["token_count"],
                score=float(row["score"]),
                vector_rank=row["vector_rank"],
                keyword_rank=row["keyword_rank"],
                vector_score=float(row["vector_score"]) if row["vector_score"] is not None else None,
                keyword_score=float(row["keyword_score"]) if row["keyword_score"] is not None else None,
                rrf_score=float(row["rrf_score"]) if row["rrf_score"] is not None else None,
            )
            for row in rows
        ]

        return RetrievalResponse(
            query=cleaned_query,
            mode=mode,
            chunk_config=active_config,
            results=results,
            latency_ms=round(total_ms, 2),
            embed_ms=round(embed_ms, 2),
            db_ms=round(db_ms, 2),
        )


def _format_rank(rank: int | None) -> str:
    return f"#{rank}" if rank is not None else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI smoke test for HybridRetriever.")
    parser.add_argument("--query", required=True, help="Search query text.")
    parser.add_argument(
        "--mode",
        choices=[*VALID_MODES, "all"],
        default="all",
        help="Retrieval mode to run (or 'all' to compare side-by-side).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to return.")
    parser.add_argument(
        "--config",
        default=get_settings().default_chunk_config,
        help="Chunk config to query (size256_overlap32 or size512_overlap64).",
    )
    args = parser.parse_args()

    retriever = HybridRetriever()
    modes: tuple[RetrievalMode, ...] = VALID_MODES if args.mode == "all" else (args.mode,)

    shared_vec = (
        retriever._get_embedder().embed_query(args.query)
        if any(m in ("vector_only", "hybrid_rrf") for m in modes)
        else None
    )

    for mode in modes:
        resp = retriever.retrieve(
            query=args.query,
            mode=mode,
            top_k=args.top_k,
            chunk_config=args.config,
            query_embedding=shared_vec,
        )
        print(
            f"\n=== MODE: {mode} | config={resp.chunk_config} "
            f"| db={resp.db_ms:.1f}ms | results={len(resp.results)} ==="
        )
        for idx, chunk in enumerate(resp.results, start=1):
            snippet = chunk.content.replace("\n", " ")[:110]
            print(
                f"  {idx}. {chunk.citation:34s} | score={chunk.score:.5f} "
                f"| vec={_format_rank(chunk.vector_rank):>3s} "
                f"| kw={_format_rank(chunk.keyword_rank):>3s} | {snippet}..."
            )


if __name__ == "__main__":
    main()