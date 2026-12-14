"""Phase 3 CLI runner: Test the Groq-backed guarded RAG pipeline on queries."""

from __future__ import annotations

import argparse
import sys
from typing import List

from phase2.retriever import HybridRetriever
from phase2.run import ensure_phase2_index
from phase3.pipeline import MutualFundFAQPipeline


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 Mutual Fund Facts-Only FAQ pipeline (Groq + Guardrails)."
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="User question to evaluate through Phase 3 guardrails and Groq RAG.",
    )
    args = parser.parse_args(argv)

    exact_store, vector_store = ensure_phase2_index()
    pipeline = MutualFundFAQPipeline(
        retriever=HybridRetriever(exact_store=exact_store, vector_store=vector_store)
    )
    result = pipeline.answer_query(args.query)

    print("=== Phase 3 Response ===")
    print(f"Intent        : {result.intent}")
    print(f"Matched Fund  : {result.matched_scheme_id}")
    print(f"Generator     : {result.model_name} (used_groq={result.used_groq})")
    print(f"Sentences     : {result.sentence_count}")
    print("\n" + result.formatted_text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
