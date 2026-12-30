import numpy as np
import pytest

from eval.metrics import abstention_accuracy, hit_at_k, median_latency, reciprocal_rank
from src.chunker import ChunkConfig, clean_page_text, recursive_split_text
from src.embeddings import l2_normalize
from src.generator import ABSTENTION_MESSAGE, GroundedGenerator, extract_citations, verify_citations
from src.retriever import RetrievalResponse, RetrievedChunk, compute_rrf_score


def _make_chunk(doc: str, page: int, content: str = "Sample text") -> RetrievedChunk:
    return RetrievedChunk(
        id=1,
        doc_name=doc,
        page_number=page,
        chunk_index=0,
        chunk_config="size512_overlap64",
        content=content,
        token_count=10,
        score=0.9,
    )


def test_clean_page_text_strips_nul_and_rejoins_hyphens() -> None:
    raw = "Indirect prompt in-\njection\x00 under   NISTAML.015\r\n\r\n\r\nSection 2"
    cleaned = clean_page_text(raw)
    assert "\x00" not in cleaned
    assert "injection" in cleaned
    assert "NISTAML.015" in cleaned
    assert "\n\n\n" not in cleaned


def test_recursive_split_respects_size_and_overlap() -> None:
    cfg = ChunkConfig(name="test", chunk_size_chars=120, overlap_chars=25)
    sentences = " ".join(f"Sentence number {i} discusses NISTAML.015 defenses." for i in range(12))
    chunks = recursive_split_text(sentences, cfg)
    assert len(chunks) >= 3
    assert all(len(c) <= cfg.chunk_size_chars for c in chunks)
    # Adjacent chunks should share overlapping words
    first_tail_words = set(chunks[0].split()[-4:])
    second_head_words = set(chunks[1].split()[:8])
    assert first_tail_words & second_head_words


def test_chunk_config_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        ChunkConfig(name="bad", chunk_size_chars=100, overlap_chars=100)


def test_l2_normalize_produces_unit_norm_and_handles_zero() -> None:
    vec = l2_normalize([3.0, 4.0, 0.0])
    assert vec.dtype == np.float32
    assert pytest.approx(float(np.linalg.norm(vec)), abs=1e-6) == 1.0

    zero = l2_normalize([0.0, 0.0, 0.0])
    assert float(np.linalg.norm(zero)) == 0.0


def test_compute_rrf_score_matches_formula() -> None:
    # Present in both lists at rank #1 with k=60 => 2 / 61
    assert pytest.approx(compute_rrf_score(1, 1, k=60), rel=1e-6) == 2.0 / 61.0
    # Present only in vector at rank #3 => 1 / 63
    assert pytest.approx(compute_rrf_score(3, None, k=60), rel=1e-6) == 1.0 / 63.0
    # Fused rank (#3 vec + #2 kw) beats single-list #1
    assert compute_rrf_score(3, 2, k=60) > compute_rrf_score(1, None, k=60)


def test_citation_extraction_and_verification() -> None:
    chunks = [
        _make_chunk("nist_ai_100_2_e2025.pdf", 63),
        _make_chunk("owasp_llm_top10_2025.pdf", 7),
    ]
    answer = (
        "Indirect injection uses external data [nist_ai_100_2_e2025.pdf, p. 63]. "
        "Direct injection alters prompts [owasp_llm_top10_2025.pdf, p. 7]. "
        "Fake cite [invented.pdf, p. 99]."
    )
    extracted = extract_citations(answer)
    assert len(extracted) == 3

    audit = verify_citations(answer, chunks)
    assert audit.valid == ["[nist_ai_100_2_e2025.pdf, p. 63]", "[owasp_llm_top10_2025.pdf, p. 7]"]
    assert audit.invalid == ["[invented.pdf, p. 99]"]
    assert not audit.all_valid


def test_generator_short_circuits_abstention_on_empty_retrieval() -> None:
    gen = GroundedGenerator.__new__(GroundedGenerator)
    gen.model = "test-model"
    empty_retrieval = RetrievalResponse(
        query="What is EU AI Act Article 99?",
        mode="keyword_only",
        chunk_config="size512_overlap64",
        results=[],
        latency_ms=5.0,
        embed_ms=0.0,
        db_ms=5.0,
    )
    resp = gen.generate(empty_retrieval)
    assert resp.abstained is True
    assert resp.answer == ABSTENTION_MESSAGE
    assert resp.generation_ms == 0.0


def test_eval_metrics_calculations() -> None:
    retrieved = [
        ("other.pdf", 1),
        ("nist_ai_100_1.pdf", 12),
        ("nist_ai_100_2_e2025.pdf", 63),
    ]
    assert hit_at_k(retrieved, "nist_ai_100_2_e2025.pdf", [63, 64], k=3) == 1.0
    assert hit_at_k(retrieved, "nist_ai_100_2_e2025.pdf", [63, 64], k=2) == 0.0
    assert pytest.approx(reciprocal_rank(retrieved, "nist_ai_100_2_e2025.pdf", [63]), rel=1e-6) == 1.0 / 3.0
    assert abstention_accuracy([(True, True), (False, False), (True, False), (False, False)]) == 0.75
    assert median_latency([10.0, 50.0, 20.0]) == 20.0