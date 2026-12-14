"""Phase 2 CLI runner: Build SQLite + Vector hybrid index from Phase 1 processed JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Tuple

from config.settings import PROCESSED_DATA_DIR
from ingestion.parser import GeneralFAQRecord, SchemeFactRecord
from phase2.chunker import build_all_chunks
from phase2.retriever import HybridRetriever
from phase2.store import ExactSchemeStore, LocalVectorStore


def load_phase1_records(
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Tuple[List[SchemeFactRecord], List[GeneralFAQRecord]]:
    """Load Phase 1 per-scheme JSON files (with combined schemes.json fallback) and general FAQs."""
    schemes_dir = processed_dir / "schemes"
    schemes_path = processed_dir / "schemes.json"
    general_path = processed_dir / "general_faqs.json"

    schemes: List[SchemeFactRecord] = []
    general_faqs: List[GeneralFAQRecord] = []

    per_scheme_files = sorted(schemes_dir.glob("*.json")) if schemes_dir.exists() else []
    if per_scheme_files:
        for file_path in per_scheme_files:
            raw_item = json.loads(file_path.read_text(encoding="utf-8"))
            schemes.append(SchemeFactRecord(**raw_item))
    elif schemes_path.exists():
        raw_schemes = json.loads(schemes_path.read_text(encoding="utf-8"))
        schemes = [SchemeFactRecord(**item) for item in raw_schemes]

    if general_path.exists():
        raw_general = json.loads(general_path.read_text(encoding="utf-8"))
        general_faqs = [GeneralFAQRecord(**item) for item in raw_general]

    return schemes, general_faqs


def ensure_phase2_index(
    exact_store: ExactSchemeStore | None = None,
    vector_store: LocalVectorStore | None = None,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Tuple[ExactSchemeStore, LocalVectorStore]:
    """Auto-build the SQLite and vector index from Phase 1 JSON if currently empty."""
    exact = exact_store or ExactSchemeStore()
    vec = vector_store or LocalVectorStore()

    if exact.list_schemes() and vec._chunks:
        return exact, vec

    schemes, general_faqs = load_phase1_records(processed_dir)
    if schemes or general_faqs:
        chunks = build_all_chunks(schemes, general_faqs)
        exact.replace_all(schemes, chunks)
        vec.build_and_persist(chunks)
    return exact, vec


def run_phase2(
    processed_dir: Path = PROCESSED_DATA_DIR,
    test_query: str | None = None,
) -> int:
    """Build Phase 2 dual index and optionally run a retrieval smoke query."""
    schemes, general_faqs = load_phase1_records(processed_dir)
    chunks = build_all_chunks(schemes, general_faqs)

    exact_store = ExactSchemeStore()
    exact_store.replace_all(schemes, chunks)

    vector_store = LocalVectorStore()
    vector_store.build_and_persist(chunks)

    print("=== Phase 2 Indexing Summary ===")
    print(f"Schemes indexed     : {len(schemes)}")
    print(f"General docs loaded : {len(general_faqs)}")
    print(f"Total chunks built  : {len(chunks)}")
    print(f"SQLite index DB     : {exact_store.db_path}")
    print(f"Vector store dir    : {vector_store.vector_dir}")

    if not chunks:
        print(
            "\nWarning: 0 chunks indexed because Phase 1 processed files are currently empty. "
            "Populate data/processed/schemes.json via Phase 1 and re-run."
        )

    if test_query:
        retriever = HybridRetriever(exact_store=exact_store, vector_store=vector_store)
        evidence = retriever.retrieve(test_query)
        print(f"\n=== Retrieval Test: '{test_query}' ===")
        print(f"Topic hint       : {evidence.detected_topic}")
        print(f"Matched schemes  : {[m.scheme_id for m in evidence.matched_schemes]}")
        print(f"Source URL       : {evidence.primary_source_url}")
        print(f"Last updated     : {evidence.last_updated}")
        for idx, chunk in enumerate(evidence.chunks, start=1):
            print(f"  [{idx}] ({chunk.topic}) {chunk.text}")

    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 chunking, SQLite/vector indexing, and hybrid retrieval check."
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional query string to test hybrid retrieval after indexing.",
    )
    args = parser.parse_args(argv)
    return run_phase2(test_query=args.query)


if __name__ == "__main__":
    sys.exit(main())
