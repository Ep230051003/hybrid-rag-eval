import streamlit as st

from src.config import get_settings
from src.db import get_connection
from src.generator import GenerationResponse, GroundedGenerator
from src.retriever import HybridRetriever, RetrievalMode, RetrievedChunk

MODE_LABELS: dict[str, RetrievalMode] = {
    "Vector Only": "vector_only",
    "Keyword Only": "keyword_only",
    "Hybrid RRF": "hybrid_rrf",
}

SAMPLE_QUERIES: list[tuple[str, str]] = [
    (
        "Exact-Term (Attack ID)",
        "What is NISTAML.015 indirect prompt injection and how does it differ from direct prompt injection?",
    ),
    (
        "Exact-Term (OWASP Code)",
        "What risks are covered under LLM08:2025 Vector and Embedding Weaknesses?",
    ),
    (
        "Semantic (Concept)",
        "How can organizations prevent generative AI models from fabricating plausible but false facts?",
    ),
    (
        "Unanswerable (Abstention)",
        "What is the exact maximum administrative fine percentage under Article 99 of the EU AI Act?",
    ),
]


@st.cache_resource
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


@st.cache_resource
def get_generator() -> GroundedGenerator:
    return GroundedGenerator()


@st.cache_data(ttl=60)
def load_corpus_stats() -> list[dict]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    chunk_config,
                    COUNT(*) AS chunks,
                    COUNT(DISTINCT doc_name) AS docs,
                    ROUND(AVG(token_count))::int AS avg_tokens
                FROM document_chunks
                GROUP BY chunk_config
                ORDER BY chunk_config;
                """
            )
            return list(cur.fetchall())


def _fmt_rank(rank: int | None) -> str:
    return f"#{rank}" if rank is not None else "—"


def _fmt_score(score: float | None, decimals: int = 4) -> str:
    return f"{score:.{decimals}f}" if score is not None else "—"


def build_breakdown_rows(chunks: list[RetrievedChunk]) -> list[dict]:
    rows: list[dict] = []
    for final_rank, c in enumerate(chunks, start=1):
        rows.append(
            {
                "Rank": final_rank,
                "Source": c.doc_name,
                "Page": c.page_number,
                "Vector Rank": _fmt_rank(c.vector_rank),
                "Keyword Rank": _fmt_rank(c.keyword_rank),
                "RRF Score": _fmt_score(c.rrf_score, 5),
                "Vector Cosine": _fmt_score(c.vector_score, 4),
                "Keyword Score": _fmt_score(c.keyword_score, 4),
                "Tokens": c.token_count or 0,
            }
        )
    return rows


def render_answer_panel(resp: GenerationResponse, mode_label: str) -> None:
    st.subheader("Answer")
    st.caption(f"Evaluated query: *{resp.query}*")
    if resp.abstained:
        st.warning(f"**Abstained (Insufficient Evidence):** {resp.answer}")
    else:
        with st.container(border=True):
            st.markdown(resp.answer)
            if resp.citations_used:
                badges = "  ".join(f"`{tag}`" for tag in resp.citations_used)
                st.caption(f"Verified Sources: {badges}")
            if not resp.citation_audit.all_valid:
                st.error(
                    f"Unmatched citations detected: {', '.join(resp.citation_audit.invalid)}"
                )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mode", mode_label)
    c2.metric(
        "Retrieval Latency",
        f"{resp.retrieval.latency_ms:.0f} ms",
        help=f"Embed: {resp.retrieval.embed_ms:.0f} ms | PostgreSQL: {resp.retrieval.db_ms:.1f} ms",
    )
    c3.metric("Generation Latency", f"{resp.generation_ms:.0f} ms")
    c4.metric("Total Latency", f"{resp.total_ms:.0f} ms")

    expander_title = (
        f"Inspected Chunks ({len(resp.retrieval.results)} retrieved · insufficient evidence · {resp.retrieval.chunk_config})"
        if resp.abstained
        else f"Retrieval Breakdown ({len(resp.retrieval.results)} chunks · {resp.retrieval.chunk_config})"
    )
    with st.expander(expander_title, expanded=False):
        if not resp.retrieval.results:
            st.info("No chunks matched this query in PostgreSQL.")
            return

        rows = build_breakdown_rows(resp.retrieval.results)
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            column_config={
                "Rank": st.column_config.NumberColumn("Final Rank", width="small"),
                "Page": st.column_config.NumberColumn("Page", format="p. %d", width="small"),
                "Tokens": st.column_config.NumberColumn("Est. Tokens", width="small"),
            },
        )

        st.markdown("**Retrieved Chunk Contexts**")
        for idx, chunk in enumerate(resp.retrieval.results, start=1):
            meta = (
                f"**#{idx} — {chunk.citation}** · "
                f"Vec: `{_fmt_rank(chunk.vector_rank)}` | "
                f"KW: `{_fmt_rank(chunk.keyword_rank)}` | "
                f"RRF: `{_fmt_score(chunk.rrf_score, 5)}` | "
                f"Score: `{chunk.score:.4f}`"
            )
            with st.container(border=True):
                st.markdown(meta)
                st.write(chunk.content)


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG Engine",
        layout="wide",
    )
    settings = get_settings()

    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""
    if "last_response" not in st.session_state:
        st.session_state["last_response"] = None
    if "last_mode_label" not in st.session_state:
        st.session_state["last_mode_label"] = "Hybrid RRF"

    st.title("Hybrid RAG Engine (PostgreSQL + pgvector)")
    st.caption(
        f"Dense Cosine (HNSW) + Full-Text Search (GIN / ts_rank_cd) fused via SQL RRF (k={settings.rrf_k}) · "
        f"Embeddings: `{settings.embedding_model}` (768-dim) · Generator: `{settings.generation_model}`"
    )

    with st.sidebar:
        st.header("Configuration")
        for label, sample_q in SAMPLE_QUERIES:
            if st.button(label, width="stretch"):
                st.session_state["query_input"] = sample_q
                st.session_state["last_response"] = None

        try:
            corpus_stats = load_corpus_stats()
        except Exception as exc:
            st.error(f"Database connection failed: {exc}")
            st.stop()

        available_configs = [row["chunk_config"] for row in corpus_stats]
        if not available_configs:
            st.warning("No chunks found in PostgreSQL. Run `python -m src.ingest --all` first.")
            st.stop()

        default_idx = (
            available_configs.index(settings.default_chunk_config)
            if settings.default_chunk_config in available_configs
            else 0
        )
        chunk_config = st.selectbox(
            "Chunking Config",
            options=available_configs,
            index=default_idx,
            help="Switch between benchmarked chunking configurations stored in PostgreSQL.",
        )
        top_k = st.slider("Top-K Chunks", min_value=3, max_value=10, value=5, step=1)

        st.divider()
        st.subheader("Indexed Corpus")
        for row in corpus_stats:
            active_tag = " (active)" if row["chunk_config"] == chunk_config else ""
            st.markdown(
                f"- **{row['chunk_config']}**{active_tag}: "
                f"{row['chunks']:,} chunks · {row['docs']} PDFs · ~{row['avg_tokens']} tok/chunk"
            )

        st.divider()
        st.subheader("Sample Queries")
        for label, sample_q in SAMPLE_QUERIES:
            if st.button(label, width="stretch"):
                st.session_state["query_input"] = sample_q

    tab_qa, tab_diff = st.tabs(["Ask & Verify", "3-Mode Retrieval Diff"])

    with tab_qa:
        selected_label = st.segmented_control(
            "Retrieval Mode",
            options=list(MODE_LABELS.keys()),
            default="Hybrid RRF",
            selection_mode="single",
        )
        mode_label = selected_label or "Hybrid RRF"
        mode_key: RetrievalMode = MODE_LABELS[mode_label]

        with st.form("rag_query_form", clear_on_submit=False):
            query = st.text_area(
                "Ask a question about the AI Security, Governance & RAG corpus",
                key="query_input",
                height=80,
                placeholder="e.g., What is NISTAML.015 indirect prompt injection?",
            )
            submitted = st.form_submit_button("Run Hybrid RAG", type="primary")

        if submitted:
            cleaned = query.strip()
            if not cleaned:
                st.warning("Enter a question before running retrieval.")
            else:
                with st.spinner(f"Retrieving ({mode_label}) and generating grounded answer..."):
                    retriever = get_retriever()
                    generator = get_generator()
                    retrieval = retriever.retrieve(
                        query=cleaned,
                        mode=mode_key,
                        top_k=top_k,
                        chunk_config=chunk_config,
                    )
                    response = generator.generate(retrieval)
                    st.session_state["last_response"] = response
                    st.session_state["last_mode_label"] = mode_label

        if st.session_state["last_response"] is not None:
            render_answer_panel(
                st.session_state["last_response"],
                st.session_state["last_mode_label"],
            )

    with tab_diff:
        st.write(
            "Compare top-K retrieved sources across **Vector Only**, **Keyword Only**, and **Hybrid RRF** "
            "side-by-side (retrieval only — 1 embedding call, 0 generation calls)."
        )
        diff_query = st.text_input(
            "Comparison Query",
            value=st.session_state.get("query_input", ""),
            placeholder="e.g., What is NISTAML.015 indirect prompt injection?",
            key="diff_query_input",
        )
        run_diff = st.button("Compare All 3 Modes", type="primary")

        if run_diff:
            cleaned_diff = diff_query.strip()
            if not cleaned_diff:
                st.warning("Enter a comparison query first.")
            else:
                with st.spinner("Running Vector, Keyword, and Hybrid RRF queries..."):
                    retriever = get_retriever()
                    shared_vec = retriever._get_embedder().embed_query(cleaned_diff)
                    cols = st.columns(3)
                    for col, (label, mode_val) in zip(cols, MODE_LABELS.items()):
                        res = retriever.retrieve(
                            query=cleaned_diff,
                            mode=mode_val,
                            top_k=top_k,
                            chunk_config=chunk_config,
                            query_embedding=shared_vec if mode_val != "keyword_only" else None,
                        )
                        with col:
                            st.subheader(label)
                            st.caption(f"PostgreSQL: {res.db_ms:.1f} ms · {len(res.results)} results")
                            for rank, chunk in enumerate(res.results, start=1):
                                with st.container(border=True):
                                    st.markdown(f"**#{rank} {chunk.citation}**")
                                    st.caption(
                                        f"Score: `{chunk.score:.5f}` | "
                                        f"Vec: `{_fmt_rank(chunk.vector_rank)}` | "
                                        f"KW: `{_fmt_rank(chunk.keyword_rank)}`"
                                    )
                                    st.write(chunk.content[:240] + ("..." if len(chunk.content) > 240 else ""))


if __name__ == "__main__":
    main()