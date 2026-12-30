import argparse
from dataclasses import dataclass
import re
import time

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from src.config import get_settings
from src.retriever import HybridRetriever, RetrievalMode, RetrievalResponse, RetrievedChunk, VALID_MODES

ABSTENTION_MESSAGE = (
    "I cannot answer this question because the retrieved documents do not contain sufficient evidence."
)

CITATION_PATTERN = re.compile(r"\[([^,\[\]]+?\.pdf),\s*p\.\s*(\d+)\]")

SYSTEM_PROMPT = f"""You are a strict, evidence-grounded technical QA assistant for AI security, governance, and RAG literature.

RULES (follow without exception):
1. Use ONLY the facts explicitly stated in the provided CONTEXT CHUNKS. Do NOT rely on outside knowledge, assumptions, or extrapolation.
2. Every factual statement in your answer MUST include an inline citation copied verbatim from the chunk header in the exact format: [doc_name, p. X].
   - If citing multiple pages, use separate brackets: [doc_a.pdf, p. 4] [doc_b.pdf, p. 12].
   - Never invent a document name or page number that does not appear in the provided context.
3. ABSTENTION RULE: If the provided context chunks do NOT contain enough direct evidence to answer the user's question accurately, you MUST set abstained=true, citations_used=[], and set answer to this exact sentence:
   "{ABSTENTION_MESSAGE}"
4. Do NOT partially answer an unanswerable question by guessing or mentioning tangential facts from the context. If the core question is unsupported (for example, asking about a regulation, fine, benchmark, or version not present in the context), abstain completely.
5. Keep grounded answers clear, concise, and technically precise.
"""


class RawGenerationOutput(BaseModel):
    abstained: bool = Field(
        description="True if the provided context lacks sufficient direct evidence to answer the question."
    )
    answer: str = Field(
        description=(
            "Concise, evidence-grounded answer with inline [doc_name, p. X] citations, "
            "or the exact required abstention message if abstained is True."
        )
    )
    citations_used: list[str] = Field(
        default_factory=list,
        description="Unique list of [doc_name, p. X] citations used in the answer.",
    )


@dataclass(frozen=True)
class CitationAudit:
    extracted: list[str]
    valid: list[str]
    invalid: list[str]

    @property
    def all_valid(self) -> bool:
        return len(self.invalid) == 0


@dataclass(frozen=True)
class GenerationResponse:
    query: str
    answer: str
    abstained: bool
    citations_used: list[str]
    citation_audit: CitationAudit
    retrieval: RetrievalResponse
    generation_ms: float
    total_ms: float
    model: str


def format_context_block(chunks: list[RetrievedChunk]) -> str:
    """Serialize retrieved chunks with unambiguous [doc_name, p. X] headers."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"--- CONTEXT {idx} | CITATION: {chunk.citation} ---"
        sections.append(f"{header}\n{chunk.content}")
    return "\n\n".join(sections)


def extract_citations(text: str) -> list[str]:
    """Extract unique [doc_name, p. X] tags in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for doc_name, page_str in CITATION_PATTERN.findall(text):
        tag = f"[{doc_name.strip()}, p. {int(page_str)}]"
        if tag not in seen:
            seen.add(tag)
            ordered.append(tag)
    return ordered


def verify_citations(answer: str, chunks: list[RetrievedChunk]) -> CitationAudit:
    """Verify every inline [doc_name, p. X] citation matches a retrieved chunk."""
    allowed = {chunk.citation for chunk in chunks}
    extracted = extract_citations(answer)
    valid = [tag for tag in extracted if tag in allowed]
    invalid = [tag for tag in extracted if tag not in allowed]
    return CitationAudit(extracted=extracted, valid=valid, invalid=invalid)


def _extract_retry_seconds(error_text: str) -> float | None:
    match = re.search(r"retry(?:\s+in|Delay['\":\s]+)(\d+(?:\.\d+)?)s", error_text, re.IGNORECASE)
    return float(match.group(1)) if match else None


class GroundedGenerator:
    """Citation-grounded Gemini generator with strict abstention enforcement."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        settings = get_settings()
        key = api_key or settings.gemini_api_key
        if not key or key == "your_gemini_api_key_here":
            raise ValueError("GEMINI_API_KEY is not set. Add your key to .env.")

        self.client = genai.Client(api_key=key)
        self.model = model or settings.generation_model

    def _build_config(self) -> types.GenerateContentConfig:
        kwargs: dict = {
            "system_instruction": SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "response_schema": RawGenerationOutput,
        }
        if "2.5" in self.model:
            kwargs["temperature"] = 0.0
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif "3." in self.model or "helium" in self.model:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            )
        return types.GenerateContentConfig(**kwargs)

    def _call_model_with_retry(self, prompt: str, max_retries: int = 5) -> RawGenerationOutput:
        config = self._build_config()

        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                if isinstance(response.parsed, RawGenerationOutput):
                    return response.parsed
                if response.text:
                    return RawGenerationOutput.model_validate_json(response.text)
                raise RuntimeError("Gemini returned an empty generation payload.")
            except APIError as exc:
                status = getattr(exc, "code", None)
                is_retryable = status in {429, 500, 502, 503, 504}
                if not is_retryable or attempt == max_retries - 1:
                    raise

                suggested = _extract_retry_seconds(str(exc)) if status == 429 else None
                if suggested is not None and suggested > 120.0:
                    raise RuntimeError(
                        f"Daily Gemini generation quota exhausted (resets in {suggested / 3600:.1f}h)."
                    ) from exc

                sleep_sec = (suggested + 2.0) if suggested is not None else min(2.0 ** attempt * 2.0, 30.0)
                print(
                    f"  [WARN] Gemini generation error ({status}); retrying in {sleep_sec:.1f}s "
                    f"(attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(sleep_sec)

        raise RuntimeError("Unreachable retry loop exit")

    def generate(self, retrieval: RetrievalResponse) -> GenerationResponse:
        """Generate a strictly grounded answer from retrieved chunks."""
        if not retrieval.results:
            empty_audit = CitationAudit(extracted=[], valid=[], invalid=[])
            return GenerationResponse(
                query=retrieval.query,
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                citations_used=[],
                citation_audit=empty_audit,
                retrieval=retrieval,
                generation_ms=0.0,
                total_ms=retrieval.latency_ms,
                model=self.model,
            )

        context_block = format_context_block(retrieval.results)
        user_prompt = (
            f"QUESTION:\n{retrieval.query}\n\n"
            f"CONTEXT CHUNKS:\n{context_block}\n\n"
            "Return JSON matching the schema. Cite sources inline as [doc_name, p. X], or abstain if unsupported."
        )

        t_gen = time.perf_counter()
        raw = self._call_model_with_retry(user_prompt)
        gen_ms = (time.perf_counter() - t_gen) * 1000.0

        abstained = raw.abstained or (ABSTENTION_MESSAGE.lower() in raw.answer.lower())
        final_answer = ABSTENTION_MESSAGE if abstained else raw.answer.strip()
        audit = verify_citations(final_answer, retrieval.results)
        citations_used = [] if abstained else audit.valid

        return GenerationResponse(
            query=retrieval.query,
            answer=final_answer,
            abstained=abstained,
            citations_used=citations_used,
            citation_audit=audit,
            retrieval=retrieval,
            generation_ms=round(gen_ms, 2),
            total_ms=round(retrieval.latency_ms + gen_ms, 2),
            model=self.model,
        )


def answer_query(
    query: str,
    mode: RetrievalMode = "hybrid_rrf",
    top_k: int = 5,
    chunk_config: str | None = None,
    retriever: HybridRetriever | None = None,
    generator: GroundedGenerator | None = None,
) -> GenerationResponse:
    """End-to-end RAG helper used by CLI, Streamlit UI, and evaluation suite."""
    active_retriever = retriever or HybridRetriever()
    active_generator = generator or GroundedGenerator()
    retrieval = active_retriever.retrieve(
        query=query,
        mode=mode,
        top_k=top_k,
        chunk_config=chunk_config,
    )
    return active_generator.generate(retrieval)


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI smoke test for citation-grounded RAG.")
    parser.add_argument("--query", required=True, help="Question to answer.")
    parser.add_argument("--mode", choices=list(VALID_MODES), default="hybrid_rrf")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--config", default=get_settings().default_chunk_config)
    args = parser.parse_args()

    resp = answer_query(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        chunk_config=args.config,
    )

    print(
        f"\n=== RAG RESPONSE | mode={resp.retrieval.mode} | config={resp.retrieval.chunk_config} "
        f"| model={resp.model} | abstained={resp.abstained} ==="
    )
    print(f"Latency: retrieval={resp.retrieval.latency_ms:.1f}ms | gen={resp.generation_ms:.1f}ms | total={resp.total_ms:.1f}ms")
    print(f"\nAnswer:\n{resp.answer}")
    print(f"\nVerified citations: {resp.citations_used}")
    if resp.citation_audit.invalid:
        print(f"[WARN] Invalid/unmatched citations: {resp.citation_audit.invalid}")


if __name__ == "__main__":
    main()