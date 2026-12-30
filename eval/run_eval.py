import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

from google import genai
from google.genai import types
from google.genai.errors import APIError
import numpy as np
from pydantic import BaseModel, Field

from eval.metrics import abstention_accuracy, hit_at_k, median_latency, reciprocal_rank
from src.chunker import PRESET_CONFIGS
from src.config import get_settings
from src.generator import GroundedGenerator, format_context_block
from src.retriever import HybridRetriever, RetrievalMode, VALID_MODES

JUDGE_SYSTEM_PROMPT = """You are a strict RAG faithfulness evaluator.
Given a QUESTION, RETRIEVED CONTEXT CHUNKS, and a MODEL ANSWER:
- Score faithful=true ONLY if every factual claim and inline citation in the MODEL ANSWER is directly supported by the RETRIEVED CONTEXT CHUNKS without hallucination or external knowledge.
- If the MODEL ANSWER abstained when the context lacked evidence, score faithful=true.
- If the MODEL ANSWER invented facts, contradicted the context, or fabricated a citation, score faithful=false.
Keep reason concise (1 sentence)."""


class JudgeVerdict(BaseModel):
    faithful: bool = Field(description="True if every claim in the answer is grounded in the context.")
    score: float = Field(ge=0.0, le=1.0, description="1.0 for fully faithful, 0.5 partially grounded, 0.0 unfaithful.")
    reason: str = Field(description="One-sentence justification.")


def _extract_retry_seconds(error_text: str) -> float | None:
    match = re.search(r"retry(?:\s+in|Delay['\":\s]+)(\d+(?:\.\d+)?)s", error_text, re.IGNORECASE)
    return float(match.group(1)) if match else None


class FaithfulnessJudge:
    """LLM-as-a-Judge scoring answer faithfulness against retrieved chunks."""

    def __init__(self, model: str | None = None) -> None:
        settings = get_settings()
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model = model or settings.generation_model

    def _build_config(self) -> types.GenerateContentConfig:
        kwargs: dict = {
            "system_instruction": JUDGE_SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "response_schema": JudgeVerdict,
        }
        if "3." in self.model or "helium" in self.model:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            )
        return types.GenerateContentConfig(**kwargs)

    def evaluate(self, question: str, context_block: str, answer: str, max_retries: int = 5) -> JudgeVerdict:
        prompt = (
            f"QUESTION:\n{question}\n\n"
            f"RETRIEVED CONTEXT CHUNKS:\n{context_block}\n\n"
            f"MODEL ANSWER:\n{answer}\n\n"
            "Evaluate faithfulness strictly against the retrieved context."
        )
        config = self._build_config()

        for attempt in range(max_retries):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                if isinstance(resp.parsed, JudgeVerdict):
                    return resp.parsed
                if resp.text:
                    return JudgeVerdict.model_validate_json(resp.text)
                raise RuntimeError("Empty judge payload")
            except APIError as exc:
                status = getattr(exc, "code", None)
                if status not in {429, 500, 502, 503, 504} or attempt == max_retries - 1:
                    raise
                suggested = _extract_retry_seconds(str(exc)) if status == 429 else None
                if suggested is not None and suggested > 120.0:
                    raise RuntimeError(f"Daily Gemini quota exhausted (resets in {suggested / 3600:.1f}h).") from exc
                sleep_sec = (suggested + 2.0) if suggested is not None else min(2.0 ** attempt * 2.0, 30.0)
                print(f"  [WARN] Judge API error ({status}); sleeping {sleep_sec:.1f}s...")
                time.sleep(sleep_sec)

        raise RuntimeError("Unreachable retry loop exit")


def precompute_embeddings(
    golden_items: list[dict],
    retriever: HybridRetriever,
) -> dict[str, np.ndarray]:
    """Embed each golden question once and reuse across all modes & chunk configs."""
    print(f"Precomputing query embeddings for {len(golden_items)} questions...")
    embedder = retriever._get_embedder()
    cache: dict[str, np.ndarray] = {}
    for item in golden_items:
        cache[item["id"]] = embedder.embed_query(item["question"])
    return cache


def run_single_config(
    golden_items: list[dict],
    mode: RetrievalMode,
    chunk_config: str,
    top_k: int,
    retriever: HybridRetriever,
    embed_cache: dict[str, np.ndarray],
    generator: GroundedGenerator | None,
    judge: FaithfulnessJudge | None,
    call_delay: float,
) -> dict:
    print(f"\n--- Evaluating mode={mode} | config={chunk_config} | top_k={top_k} ---")
    records: list[dict] = []

    for item in golden_items:
        qid = item["id"]
        question = item["question"]
        unanswerable = bool(item["unanswerable"])
        expected_doc = item.get("expected_doc")
        expected_pages = item.get("expected_pages") or []

        vec = embed_cache[qid] if mode != "keyword_only" else None
        ret = retriever.retrieve(
            query=question,
            mode=mode,
            top_k=top_k,
            chunk_config=chunk_config,
            query_embedding=vec,
        )
        retrieved_pairs = [(c.doc_name, c.page_number) for c in ret.results]

        h3 = None if unanswerable else hit_at_k(retrieved_pairs, expected_doc, expected_pages, k=3)
        h5 = None if unanswerable else hit_at_k(retrieved_pairs, expected_doc, expected_pages, k=5)
        rr = None if unanswerable else reciprocal_rank(retrieved_pairs, expected_doc, expected_pages)

        gen_data: dict = {}
        if generator is not None:
            gen_resp = generator.generate(ret)
            if call_delay > 0:
                time.sleep(call_delay)

            verdict: JudgeVerdict | None = None
            if judge is not None and not gen_resp.abstained and ret.results:
                context_block = format_context_block(ret.results)
                verdict = judge.evaluate(question, context_block, gen_resp.answer)
                if call_delay > 0:
                    time.sleep(call_delay)

            gen_data = {
                "abstained": gen_resp.abstained,
                "answer": gen_resp.answer,
                "citations_used": gen_resp.citations_used,
                "all_citations_valid": gen_resp.citation_audit.all_valid,
                "generation_ms": gen_resp.generation_ms,
                "total_ms": gen_resp.total_ms,
                "faithful": verdict.faithful if verdict is not None else (True if (unanswerable and gen_resp.abstained) else None),
                "faithfulness_score": verdict.score if verdict is not None else (1.0 if (unanswerable and gen_resp.abstained) else None),
                "judge_reason": verdict.reason if verdict is not None else ("Correct abstention" if (unanswerable and gen_resp.abstained) else ""),
            }

        records.append(
            {
                "id": qid,
                "category": item["category"],
                "unanswerable": unanswerable,
                "expected_doc": expected_doc,
                "expected_pages": expected_pages,
                "retrieved_sources": [f"{d}:p{p}" for d, p in retrieved_pairs],
                "db_ms": ret.db_ms,
                "hit_at_3": h3,
                "hit_at_5": h5,
                "rr": rr,
                **gen_data,
            }
        )

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    answerable_recs = [r for r in records if not r["unanswerable"]]
    exact_recs = [r for r in answerable_recs if r["category"] == "exact_term"]
    sem_recs = [r for r in answerable_recs if r["category"] == "semantic"]

    summary: dict = {
        "mode": mode,
        "chunk_config": chunk_config,
        "n_total": len(records),
        "hit_at_3": _avg([r["hit_at_3"] for r in answerable_recs]),
        "hit_at_5": _avg([r["hit_at_5"] for r in answerable_recs]),
        "mrr": _avg([r["rr"] for r in answerable_recs]),
        "exact_hit_at_3": _avg([r["hit_at_3"] for r in exact_recs]),
        "exact_mrr": _avg([r["rr"] for r in exact_recs]),
        "semantic_hit_at_3": _avg([r["hit_at_3"] for r in sem_recs]),
        "semantic_mrr": _avg([r["rr"] for r in sem_recs]),
        "median_db_ms": round(median_latency([r["db_ms"] for r in records]), 2),
    }

    if generator is not None:
        abst_pairs = [(r["unanswerable"], r["abstained"]) for r in records]
        unans_recs = [r for r in records if r["unanswerable"]]
        faith_scores = [r["faithfulness_score"] for r in records if r.get("faithfulness_score") is not None]
        valid_cites = [r["all_citations_valid"] for r in records if not r["abstained"]]
        summary.update(
            {
                "abstention_accuracy": round(abstention_accuracy(abst_pairs), 4),
                "unanswerable_abstain_rate": _avg([1.0 if r["abstained"] else 0.0 for r in unans_recs]),
                "false_abstention_rate": _avg([1.0 if r["abstained"] else 0.0 for r in answerable_recs]),
                "faithfulness": _avg(faith_scores),
                "citation_validity": _avg([1.0 if v else 0.0 for v in valid_cites]),
                "median_gen_ms": round(median_latency([r["generation_ms"] for r in records]), 1),
            }
        )

    print(
        f"  Hit@3={summary['hit_at_3']:.2%} | Hit@5={summary['hit_at_5']:.2%} "
        f"| MRR={summary['mrr']:.4f} | Exact-H@3={summary['exact_hit_at_3']:.2%} "
        f"| Sem-H@3={summary['semantic_hit_at_3']:.2%} | Med DB={summary['median_db_ms']:.1f}ms"
    )
    if generator is not None:
        print(
            f"  Faithfulness={summary['faithfulness']:.2%} "
            f"| AbstentionAcc={summary['abstention_accuracy']:.2%} "
            f"| UnansAbstain={summary['unanswerable_abstain_rate']:.2%} "
            f"| CiteValid={summary['citation_validity']:.2%} "
            f"| Med Gen={summary['median_gen_ms']:.0f}ms"
        )

    return {"summary": summary, "records": records}


def render_markdown_table(summaries: list[dict], include_gen: bool) -> str:
    if include_gen:
        header = (
            "| Mode | Chunk Config | Hit@3 | Hit@5 | MRR | Exact H@3 | Sem H@3 | "
            "Faithfulness | Abstention Acc | Med DB (ms) | Med Gen (ms) |\n"
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        rows = [
            f"| `{s['mode']}` | `{s['chunk_config']}` | {s['hit_at_3']:.1%} | {s['hit_at_5']:.1%} | "
            f"{s['mrr']:.3f} | {s['exact_hit_at_3']:.1%} | {s['semantic_hit_at_3']:.1%} | "
            f"{s['faithfulness']:.1%} | {s['abstention_accuracy']:.1%} | "
            f"{s['median_db_ms']:.1f} | {s['median_gen_ms']:.0f} |"
            for s in summaries
        ]
    else:
        header = (
            "| Mode | Chunk Config | Hit@3 | Hit@5 | MRR | Exact H@3 | Sem H@3 | Med DB (ms) |\n"
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        rows = [
            f"| `{s['mode']}` | `{s['chunk_config']}` | {s['hit_at_3']:.1%} | {s['hit_at_5']:.1%} | "
            f"{s['mrr']:.3f} | {s['exact_hit_at_3']:.1%} | {s['semantic_hit_at_3']:.1%} | "
            f"{s['median_db_ms']:.1f} |"
            for s in summaries
        ]
    return "\n".join([header, *rows])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run quantitative Hybrid RAG evaluation suite.")
    parser.add_argument("--golden-set", type=Path, default=Path("eval/golden_set.json"))
    parser.add_argument("--modes", nargs="+", choices=list(VALID_MODES), default=list(VALID_MODES))
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=list(PRESET_CONFIGS.keys()),
        default=[get_settings().default_chunk_config],
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Benchmark retrieval metrics only (Hit@3, Hit@5, MRR, DB latency; 0 generation/judge calls).",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Run retrieval + generation without LLM-as-a-Judge faithfulness scoring.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to pause between Gemini generation/judge calls (helps free-tier RPM limits).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    golden_items = json.loads(args.golden_set.read_text(encoding="utf-8"))

    retriever = HybridRetriever()
    embed_cache = precompute_embeddings(golden_items, retriever)

    generator = None if args.retrieval_only else GroundedGenerator()
    judge = None if (args.retrieval_only or args.skip_judge) else FaithfulnessJudge()

    runs: list[dict] = []
    for cfg in args.configs:
        for mode in args.modes:
            runs.append(
                run_single_config(
                    golden_items=golden_items,
                    mode=mode,
                    chunk_config=cfg,
                    top_k=args.top_k,
                    retriever=retriever,
                    embed_cache=embed_cache,
                    generator=generator,
                    judge=judge,
                    call_delay=args.delay,
                )
            )

    summaries = [r["summary"] for r in runs]
    md_table = render_markdown_table(summaries, include_gen=not args.retrieval_only)
    print("\n=== BENCHMARK SUMMARY ===\n")
    print(md_table)

    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = "retrieval" if args.retrieval_only else "full"

    json_path = out_dir / f"eval_{tag}_{ts}.json"
    csv_path = out_dir / f"eval_{tag}_{ts}.csv"
    md_path = out_dir / f"eval_{tag}_{ts}.md"

    json_path.write_text(json.dumps({"summaries": summaries, "runs": runs}, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    md_path.write_text(md_table + "\n", encoding="utf-8")

    print(f"\nSaved results:\n  - {json_path}\n  - {csv_path}\n  - {md_path}")


if __name__ == "__main__":
    main()