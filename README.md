# Hybrid RAG Engine with Quantitative Evaluation Suite

A production-structured **Hybrid Retrieval-Augmented Generation (RAG)** system built on **PostgreSQL 17 + pgvector (Docker)**, **Google Gemini API (`google-genai`)**, **PyMuPDF**, and **Streamlit**, backed by an automated 25-question benchmark suite measuring retrieval, grounding, abstention, and latency tradeoffs.

## Architecture

1. **Storage & Indexing (`db/init.sql`, `docker-compose.yml`):**
   - `pgvector/pgvector:pg17` storing `doc_name`, `page_number`, `chunk_config`, `content`, a generated `tsvector` column (`GIN` index), and `VECTOR(768)` embeddings (`HNSW` cosine index with `m=16, ef_construction=64`).
   - Uses `SET LOCAL hnsw.iterative_scan = 'strict_order'` inside filtered transactions to prevent HNSW under-retrieval across multi-config tables.
2. **Page-Aware Ingestion (`src/chunker.py`, `src/embeddings.py`, `src/ingest.py`):**
   - Page-bounded recursive chunker via `PyMuPDF` preserving exact `[doc_name, p. X]` citations across two benchmark configs (`size256_overlap32` and `size512_overlap64`).
   - `gemini-embedding-001` (`output_dimensionality=768`, manual L2 normalization, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types) with sliding-window TPM pacing, exponential backoff, and idempotent PostgreSQL upserts.
3. **Three-Mode SQL Retriever (`src/retriever.py`):**
   - `vector_only`: Cosine distance over HNSW.
   - `keyword_only`: Lexeme coverage + `ts_rank_cd` over PostgreSQL GIN `tsvector`.
   - `hybrid_rrf`: Single PostgreSQL query fusing top-20 vector and top-20 keyword CTEs via **Reciprocal Rank Fusion (k=60)** with `FULL OUTER JOIN`.
4. **Citation-Grounded Generator (`src/generator.py`):**
   - Structured JSON output (`gemini-3.5-flash-lite`) enforcing verbatim inline `[doc_name, p. X]` citations, deterministic post-generation citation auditing, and an explicit abstention rule when retrieved context lacks evidence.
5. **Interactive UI (`app.py`):**
   - Streamlit interface with a `Vector Only` / `Keyword Only` / `Hybrid RRF` toggle, chunk-config switcher, expandable **Retrieval Breakdown** (vector rank, keyword rank, cosine score, keyword score, RRF score, source page), and a **3-Mode Retrieval Diff** tab.
6. **Quantitative Evaluation & Tests (`eval/`, `tests/`):**
   - 25-question `eval/golden_set.json` (10 exact-term IDs/codes, 10 semantic, 5 in-domain unanswerable) across a 6-PDF, 323-page AI Security, Governance & RAG corpus (NIST AI 100-1, NIST AI 600-1, NIST AI 100-2e2025, OWASP LLM Top 10 v2025, NCSC Secure AI Guidelines, Lewis et al. 2020 RAG).
   - Automated `Hit@3`, `Hit@5`, `MRR`, LLM-as-a-Judge Faithfulness, Citation Validity, Abstention Accuracy, and Median Latency reporting, plus offline `pytest` unit tests.

---

## Benchmark Results

### 1. Retrieval Benchmark Across Chunking Configs & Modes (25 Questions)

| Mode | Chunk Config | Hit@3 | Hit@5 | MRR | Exact H@3 | Sem H@3 | Med DB (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | `size256_overlap32` | 95.0% | 100.0% | 0.854 | 100.0% | 90.0% | 26.9 |
| `keyword_only` | `size256_overlap32` | 80.0% | 90.0% | 0.823 | 80.0% | 80.0% | 53.1 |
| `hybrid_rrf` | `size256_overlap32` | 85.0% | 90.0% | 0.812 | 80.0% | 90.0% | 54.2 |
| `vector_only` | `size512_overlap64` | 85.0% | 95.0% | 0.850 | 80.0% | 90.0% | 25.8 |
| `keyword_only` | `size512_overlap64` | 95.0% | 95.0% | 0.867 | 90.0% | 100.0% | 46.1 |
| **`hybrid_rrf`** | **`size512_overlap64`** | **95.0%** | **95.0%** | **0.925** | **90.0%** | **100.0%** | **56.1** |

### 2. End-to-End RAG Benchmark (`size512_overlap64`, `top_k=5`)

| Mode | Hit@3 | Hit@5 | MRR | Faithfulness | Citation Validity | Abstention Acc | Unans. Abstain | Med DB (ms) | Med Gen (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vector_only` | 85.0% | 95.0% | 0.850 | 100.0% | 100.0% | 92.0% | 100.0% | 42.7 | 6190 |
| `keyword_only` | 95.0% | 95.0% | 0.867 | 100.0% | 94.4% | 92.0% | 100.0% | 50.3 | 4756 |
| **`hybrid_rrf`** | **95.0%** | **95.0%** | **0.925** | **100.0%** | **100.0%** | **96.0%** | **100.0%** | **52.3** | **4447** |

### Key Findings
- **RRF boosts top-rank precision:** Fusing dense HNSW and GIN full-text ranks raised MRR from `0.850` (`vector_only`) and `0.867` (`keyword_only`) to **`0.925`**, cutting false abstentions in half (`96.0%` overall abstention accuracy) while maintaining `100%` faithfulness and `100%` citation validity.
- **Chunk size trades off dense vs. lexical synergy:** Smaller chunks (`size256_overlap32`, 1,060 chunks) maximized pure vector recall (`100% Hit@5`) but fragmented lexical co-occurrence for `ts_rank_cd`. Wider chunks (`size512_overlap64`, 585 chunks) unlocked RRF's highest MRR (`0.925`) at 45% fewer stored vectors.

---

## Quickstart (Windows / PowerShell)

1. **Create virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
   ```
2. **Configure environment:** Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`.
3. **Start PostgreSQL 17 + pgvector:**
   ```powershell
   docker compose up -d --wait
   ```
4. **Download the 6-PDF public corpus and verify setup:**
   ```powershell
   python scripts/download_corpus.py; python -m scripts.verify_setup
   ```
5. **Ingest both chunking configurations:**
   ```powershell
   python -m src.ingest --all
   ```
6. **Launch the Streamlit app:**
   ```powershell
   streamlit run app.py
   ```
7. **Run unit tests and evaluation suite:**
   ```powershell
   pytest -v
   ```
   ```powershell
   python -m eval.run_eval --configs size512_overlap64 --modes vector_only keyword_only hybrid_rrf
   ```